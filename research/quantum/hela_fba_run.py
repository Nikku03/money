"""Experiment 61: a human cancer cell (HeLa) as a balance sheet.

The person: "ok, try on HeLa cell line", after a plan that puts a cell's simulation in layers. Only the first
layer is possible for a human cell: the balance sheet (what the chemistry can and cannot make), the same question
experiment 57 asked of the minimal cell. The layers above it (the cell moving in time, the cell in three
dimensions) have no published whole-cell model for any human cell and are not attempted.

The question. Delete one gene at a time from a human cell's metabolism. Which deletions should stop it growing,
and do the cells agree?

The pieces, all public.
 - The chemistry: Recon3D (BiGG Models), a reconstruction of human metabolism: 10,600 reactions, 5,835 substances,
   2,247 genes named by their Entrez number.
 - What the cell is fed: a defined cell-culture medium written as 48 substances it may take up (DMEM's sugar,
   amino acids, vitamins and salts, plus what serum brings). Every by-product may leave. EVERY other way in or out
   of the model is shut, the 140 "sink" reactions included, or the model feeds itself for free.
 - What HeLa switches on: the HeLa column (assay group g288) of Expression Atlas E-MTAB-2770, the RNA of 675 cancer
   cell lines (Klijn and others, 2015).
 - What the cells say: CRISPR screens of HeLa collected by BioGRID ORCS 1.1.17. Three genome-wide screens of plain
   HeLa measuring growth are used as the truth (screens 17, 1787, 1788); a gene counts as needed when at least two
   of the three call it needed. A fourth (screen 1749, on the H1HeLa variant) is kept out and used once, at the end.

The method. Flux balance analysis: the fastest the cell can make new cell, subject to every substance balancing
and every reaction staying inside its limits, solved as a linear program. A gene is deleted by shutting the
reactions whose gene rule it breaks ("A and B" needs both, "A or B" either). Genes are then RANKED by how much
growth is lost without them, because calling a gene needed outright gives too few to judge.

Usage: python -I hela_fba_run.py DATA            the run (seed 61, every covered gene)
       python -I hela_fba_run.py DATA practice   the practice pass (seed 900, a random half)
DATA holds Recon3D.json, hela_fpkm.tsv (the HeLa column pulled out of the Expression Atlas table) and orcs/ (the
BioGRID ORCS human screens). None of these files is in the repository.

Readings, fixed before the run
H1  The model and the data are what they should be: it grows on the medium; without oxygen it does not; it cannot
    do without any of the 9 amino acids a human cannot make; and the expression column reads like HeLa (GAPDH and
    ACTB above 100, haemoglobin, albumin and the muscle gene MYOD1 under 1).
H2  The truth is not a clean yardstick: the three real screens agree with each other under 20 times the base rate.
    Reported, with the ceiling that sets.
H3  The top of the plain model's list is enriched: of its top 25 genes by growth lost, at least 3 times the base
    rate are genes the cells need. Top 50, 100 and 200 are reported, and so is how many genes the model has any
    opinion about at all.
H4  Not chance: with the cells' answers shuffled 500 times, fewer than 5% of shuffles match the top 25.
H5  The chemistry earns its place: at top 25 the plain model beats both rules that use no chemistry (rank the
    genes by how many reactions they serve; rank them by how much HeLa reads them).
H6  Tailoring to HeLa (switching off the genes with no reading at all) does not do worse: at top 100, within a
    tenth of the plain model's enrichment or better.
H7  Where it is wrong, reported plainly: how many of its top 25 the cells do not back, how many needed genes it
    has no opinion about, names on both sides, and what the fourth screen says about its misses.
H8  Beside the minimal cell, reported: agreement gene by gene, and what saying "no gene is needed" would score.

Known before the run (the practice pass on a random half, out/hela_fba_practice.out; 8 of 8 marks)
- 1,031 genes, 97 of them needed by the cells (9.4%). Plain model: top 25 held 11 (44%, 4.7 times the base rate),
  top 50 14, top 100 17, top 200 24. HeLa-tailored: 10, 17, 23, 38. Shuffles never matched either.
- The ceiling: screen 17 against 1787 agreed 56%, 17 against 1788 61%, 1787 against 1788 86% (4.7 to 6.7 times the
  base rate). A model cannot do better than the screens agree.
- The model has an opinion about only 37 of 1,031 genes: deleting any of the other 994 changes nothing at all.
  That is the main limit, and it is the model's redundancy on a rich medium, not a bug.
- Called needed outright: the plain model named 6 (2 backed), the tailored one 12 (7 backed).
- Ranking by how much HeLa reads a gene, with no chemistry at all, held 9 of its top 25 (3.8 times) and beat the
  model from top 50 down. Ranking by how many reactions a gene serves was useless (0 of 25).
- Slips mended in practice: Recon3D arrives with all 1,560 exchanges AND 140 sinks open, so the cell grew at 368
  and the medium made no difference whatever was removed; every one of the 1,806 boundary reactions is now shut
  and only the medium opened (growth 5.92). One gene rule in the file is the placeholder "0" and crashed the rule
  parser. The first design called a gene needed only outright, which gave 6 calls out of 1,031: too few to judge,
  so the reading became a ranking.
- First guess that practice showed wrong: switching off every gene HeLa barely reads (a reading of 0.1 or less)
  kills the model outright (growth 0), and so does any stricter cut. Only "no reading at all" leaves it alive.
  Real context-specific methods add a gap-filling step; none is built here.

Limits
- A balance sheet has no time, no place, no amounts and no regulation. It answers "can the chemistry work", not
  "what does the cell do".
- Recon3D is generic human metabolism, not a HeLa model. HeLa carries extra chromosomes and many copy-number
  changes; none of that is here. The tailoring is one crude switch.
- Metabolism is 2,247 of HeLa's roughly 20,000 genes, and the truth covers about 2,063 of them.
- CRISPR screens are themselves noisy and disagree (H2). "Needed" means a gene scored a hit for growth, which
  depends on the library, the time and the cut each study chose.
- The expression file was downloaded in pieces and the resumed parts overlap: 4,750 of 62,864 lines were repeats
  and were dropped, keeping the first reading of each gene. The HeLa fingerprint in H1 is the check on that.
- Nothing here used the wave computer or the quantum machine. A balance sheet is a linear program: the ordinary
  computer's work, about a third of a second a solve.
- Flux balance analysis, gene-protein-reaction rules and single-gene deletion are textbook. Nothing here is new to
  science.
- HeLa cells come from a tumour taken from Henrietta Lacks in 1951 without her knowledge or consent. Everything
  used here is public, aggregate and about the cell line's chemistry.
"""

import os, sys, time, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hela_fba as hf

SCREENS = {'17': 'Hart 2015, Toronto knockout library', '1787': 'Bortolomeazzi 2021, library A',
           '1788': 'Bortolomeazzi 2021, library B'}
OTHER = '1749'          # a fourth HeLa proliferation screen, on the H1HeLa variant, kept out of the truth set
CUT = 0.1               # essential: the cell grows slower than a tenth of its best
DEPTHS = (25, 50, 100, 200)
TOP = 25                # the depth the marks are judged at
ZERO = 0.0              # a gene counts as switched off in HeLa when its reading is this or lower


def say(s):
    print(s, flush=True)


def sweep(M, trees, genes, base, tell=None):
    """Delete each gene in turn and record how fast the cell can still grow."""
    out = {}
    t0 = time.time()
    for i, g in enumerate(genes):
        v = M.grow(hf.shut_by(M, trees, {g}))
        out[g] = 0.0 if v is None else v
        if tell and (i + 1) % tell == 0:
            say('      gene %d of %d, %.0f s' % (i + 1, len(genes), time.time() - t0))
    return out


def judge(called, fit, covered):
    """How a set of called genes stands against the cells' own answer."""
    called = [g for g in called if g in covered]
    k = sum(1 for g in called if g in fit)
    base = len(fit) / len(covered)
    prec = k / len(called) if called else 0.0
    return dict(n=len(called), hit=k, precision=prec, lift=prec / base if base else 0.0,
                recall=k / len(fit) if fit else 0.0, base=base)


def main():
    D = sys.argv[1]
    practice = len(sys.argv) > 2 and sys.argv[2] == 'practice'
    seed = 900 if practice else 61
    SHUF = 100 if practice else 500
    marks = []
    T0 = time.time()
    rng = np.random.default_rng(seed)
    say('Experiment 61%s: a human cancer cell (HeLa) as a balance sheet (seed %d)' % (' (practice)' if practice else '', seed))

    def mark(name, ok):
        marks.append((name, bool(ok)))
        say('   -> %s: %s' % (name, 'HOLDS' if ok else 'DOES NOT HOLD'))

    # ---------------------------------------------------------------- H1 the model works
    say('\nH1 The model works')
    recon = os.path.join(D, 'Recon3D.json')
    M = hf.Model(recon)
    say('   Recon3D (BiGG Models): %d reactions, %d substances, %d genes; sha256 %s' % (
        len(M.rid), len(M.mid), len(M.genes), hf.sha(recon)[:16]))
    missing = M.set_medium(hf.MEDIUM)
    say('   the defined medium: %d substances may be taken up (%d names not in the model); every by-product may leave' % (
        len(hf.MEDIUM) - len(missing), len(missing)))
    say('   ways in or out of the model shut except the medium: %d of %d boundary reactions' % (
        len(M.boundary) - (len(hf.MEDIUM) - len(missing)), len(M.boundary)))
    base = M.grow()
    say('   the cell grows at %.4f (its own units) on this medium' % (base or 0))
    j = M.index['EX_o2_e']; M.lb[j] = 0.0; noair = M.grow(); M.lb[j] = -hf.UPTAKE
    aa = ['his__L', 'ile__L', 'leu__L', 'lys__L', 'met__L', 'phe__L', 'thr__L', 'trp__L', 'val__L']
    need = 0
    for a in aa:
        j = M.index['EX_%s_e' % a]; old = M.lb[j]; M.lb[j] = 0.0
        v = M.grow(); M.lb[j] = old
        need += (v is None or v < CUT * base)
    say('   without oxygen it grows at %.4f; of the 9 amino acids a human cannot make, it cannot do without %d' % (noair or 0, need))
    fp = hf.read_fpkm(os.path.join(D, 'hela_fpkm.tsv'))
    finger = {s: fp.get(s) for s in ('GAPDH', 'ACTB', 'HBB', 'ALB', 'MYOD1')}
    say('   the HeLa column of the expression table, as a fingerprint: %s' % ', '.join('%s %s' % kv for kv in finger.items()))
    ok1 = (base or 0) > 1e-6 and (noair or 0) < CUT * (base or 1) and need == 9 \
        and finger['GAPDH'] > 100 and finger['ACTB'] > 100 and max(finger['HBB'], finger['ALB'], finger['MYOD1']) < 1
    mark('H1 the model and the data are what they should be: it grows, needs air and all 9 essential amino acids, and the column looks like HeLa', ok1)

    # ---------------------------------------------------------------- the cells' own answer
    say('\nThe cells\' own answer: CRISPR screens of HeLa (BioGRID ORCS 1.1.17)')
    S = {}
    for sid, name in SCREENS.items():
        S[sid] = hf.read_screen(os.path.join(D, 'orcs', 'BIOGRID-ORCS-SCREEN_%s-1.1.17.screen.tab.txt' % sid))
        say('   screen %-5s %-36s %5d genes, %5d called needed for growth' % (
            sid, name, len(S[sid]), sum(1 for v in S[sid].values() if v[1])))
    sym = {}
    for s in S.values():
        for e, (y, _) in s.items():
            if y:
                sym.setdefault(e, y)
    ent = {g: hf.entrez(g) for g in M.genes}
    covered = sorted({g for g in M.genes if all(ent[g] in S[s] for s in SCREENS)})
    fit = {g for g in covered if sum(S[s][ent[g]][1] for s in SCREENS) >= 2}
    say('   of the model\'s %d genes, %d were tested in all three screens; %d are needed for growth in at least two (%.1f%% of them)' % (
        len(M.genes), len(covered), len(fit), 100 * len(fit) / len(covered)))

    # ---------------------------------------------------------------- H2 the ceiling
    say('\nH2 The ceiling: how well the real screens agree with each other (on those %d genes)' % len(covered))
    ceil = []
    for a in SCREENS:
        for b in SCREENS:
            if a < b:
                A = {g for g in covered if S[a][ent[g]][1]}
                B = {g for g in covered if S[b][ent[g]][1]}
                r = judge(A, B, set(covered))
                ceil.append(r['lift'])
                say('   screen %-5s against screen %-5s: of %d called needed by the first, %d are also called by the second (%.0f%%, %.1f times the %.1f%% base rate)' % (
                    a, b, r['n'], r['hit'], 100 * r['precision'], r['lift'], 100 * r['base']))
    say('   so a perfect model could reach about %.1f times the base rate here, not more' % max(ceil))
    mark('H2 the truth is not a clean yardstick: the real screens agree with each other under 20 times the base rate', max(ceil) < 20)

    # ---------------------------------------------------------------- the sweeps
    use = sorted(covered)
    if practice:
        use = sorted(rng.permutation(use)[:len(use) // 2].tolist())
    trees = [hf.parse_rule(s) for s in M.rule]
    say('\nDeleting genes one at a time (%d genes, %s)' % (len(use), 'practice: a random half' if practice else 'all that are covered'))
    cache = os.path.join(D, 'sweep_%d.json' % seed)
    kept = json.load(open(cache)) if os.path.exists(cache) else {}
    t0 = time.time()
    g_plain = {g: kept['plain'][g] for g in use} if 'plain' in kept else sweep(M, trees, use, base, tell=400)
    say('   the plain human model: %.0f s (%.2f s a gene)' % (time.time() - t0, (time.time() - t0) / len(use)))
    dead_off = {g for g in M.genes if sym.get(ent[g]) in fp and fp[sym[ent[g]]] <= ZERO}
    shut = hf.shut_by(M, trees, dead_off)
    base_h = M.grow(shut)
    say('   switching off the %d model genes with no reading at all in HeLa shuts %d reactions; the cell then grows at %.4f' % (
        len(dead_off), len(shut), base_h or 0))
    t0 = time.time()
    g_hela = dict(kept.get('hela', {}))
    for i, g in enumerate([] if g_hela else use):
        v = M.grow(sorted(set(shut) | set(hf.shut_by(M, trees, dead_off | {g}))))
        g_hela[g] = 0.0 if v is None else v
        if (i + 1) % 400 == 0:
            say('      gene %d of %d, %.0f s' % (i + 1, len(use), time.time() - t0))
    say('   the HeLa-tailored model: %.0f s' % (time.time() - t0))
    json.dump({'plain': g_plain, 'hela': g_hela, 'base': base, 'base_h': base_h}, open(cache, 'w'))
    cov = set(use)
    cov_l = sorted(cov)
    fit_use = {g for g in fit if g in cov}

    # ---------------------------------------------------------------- H3 how far down the list
    say('\nH3 The model ranks the genes by how much growth it loses without them. How many of the top ones do the cells need?')
    score = {'plain': (lambda g: 1 - g_plain[g] / (base or 1)), 'HeLa': (lambda g: 1 - g_hela[g] / (base_h or 1))}
    order, table = {}, {}
    for key in ('plain', 'HeLa'):
        order[key] = sorted(cov_l, key=lambda g: -score[key](g))
        table[key] = {n: judge(order[key][:n], fit_use, cov) for n in DEPTHS}
        say('   the %-5s model: %s' % (key, '   '.join('top %-3d %2d of %d (%.0f%%, %.1f times)' % (
            n, table[key][n]['hit'], n, 100 * table[key][n]['precision'], table[key][n]['lift']) for n in DEPTHS)))
    opin = {k: sum(1 for g in cov_l if score[k](g) > 1e-6) for k in score}
    say('   but the model has any opinion at all about only %d of %d genes (plain) and %d (HeLa-tailored): deleting any other changes nothing at all,' % (
        opin['plain'], len(cov_l), opin['HeLa']))
    say('   so below that depth the ranking is a tie and the list is no better than chance.')
    for key in ('plain', 'HeLa'):
        called = [g for g in cov_l if score[key](g) >= 1 - CUT]
        r = judge(called, fit_use, cov)
        say('   calling a gene needed outright (growth falls below a tenth): the %-5s model names %d; %d of them the cells need (%.0f%%)' % (
            key, r['n'], r['hit'], 100 * r['precision']))
    mark('H3 the top of the plain model\'s list is enriched: at top %d, at least 3 times the base rate' % TOP,
         table['plain'][TOP]['lift'] >= 3.0)

    # ---------------------------------------------------------------- H4 is it chance
    say('\nH4 Is that chance (the cells\' answers shuffled %d times, the same list lengths)' % SHUF)
    idx = {g: i for i, g in enumerate(cov_l)}
    lab = np.array([g in fit_use for g in cov_l])
    for n in (TOP, 100):
        ci = np.array([idx[g] for g in order['plain'][:n]])
        sh = np.array([lab[rng.permutation(len(cov_l))][ci].sum() for _ in range(SHUF)])
        p = float((sh >= table['plain'][n]['hit']).mean())
        say('   top %-3d: really %d; shuffled the middle is %.1f and the best of %d is %d; share of shuffles that do as well %.3f' % (
            n, table['plain'][n]['hit'], float(np.median(sh)), SHUF, int(sh.max()), p))
        if n == TOP:
            pt = p
    mark('H4 not chance: at top %d fewer than 5%% of shuffles do as well' % TOP, pt < 0.05)

    # ---------------------------------------------------------------- H5 against simple rules
    say('\nH5 Against rules that use no chemistry')
    simple = {}
    rank = {'busiest in the cell (most reactions)': (lambda g: len(M.by_gene.get(g, ()))),
            'most read in HeLa (highest reading)': (lambda g: fp.get(sym.get(ent[g], ''), -1.0))}
    for nm, f in rank.items():
        o = sorted(cov_l, key=lambda g: -f(g))
        simple[nm] = {n: judge(o[:n], fit_use, cov) for n in DEPTHS}
        say('   %-38s %s' % (nm + ':', '   '.join('top %-3d %2d (%.0f%%, %.1f times)' % (
            n, simple[nm][n]['hit'], 100 * simple[nm][n]['precision'], simple[nm][n]['lift']) for n in DEPTHS)))
    mark('H5 the chemistry earns its place: at top %d the plain model beats both simple rules' % TOP,
         all(table['plain'][TOP]['lift'] > simple[nm][TOP]['lift'] for nm in rank))

    # ---------------------------------------------------------------- H6 does tailoring help
    say('\nH6 Does tailoring to HeLa help')
    say('   at top 100: plain %.1f times the base rate, HeLa-tailored %.1f times' % (
        table['plain'][100]['lift'], table['HeLa'][100]['lift']))
    mark('H6 tailoring to HeLa does not do worse: at top 100, within a tenth of the plain model or better',
         table['HeLa'][100]['lift'] >= 0.9 * table['plain'][100]['lift'])

    # ---------------------------------------------------------------- H7 where it is wrong
    say('\nH7 Where it is wrong')
    called = [g for g in cov_l if score['plain'](g) >= 1 - CUT]
    top = order['plain'][:TOP]
    wrong = [g for g in top if g not in fit_use]
    missed = sorted(fit_use - set(order['plain'][:opin['plain']]))
    say('   of the top %d, the cells do not back %d (%.0f%%)' % (TOP, len(wrong), 100 * len(wrong) / TOP))
    say('   genes the cells need that the model has no opinion about at all: %d of %d (%.0f%%)' % (
        len(missed), len(fit_use), 100 * len(missed) / max(1, len(fit_use))))
    seen = set()
    row = []
    for g in wrong:
        s = sym.get(ent[g], ent[g])
        if s not in seen:
            seen.add(s); row.append(s)
    say('   a few it calls needed and the cells do not: %s' % ', '.join(row[:12]))
    seen = set(); row = []
    for g in missed:
        s = sym.get(ent[g], ent[g])
        if s not in seen:
            seen.add(s); row.append(s)
    say('   a few the cells need and it misses: %s' % ', '.join(row[:12]))
    other = hf.read_screen(os.path.join(D, 'orcs', 'BIOGRID-ORCS-SCREEN_%s-1.1.17.screen.tab.txt' % OTHER))
    inother = sum(1 for g in wrong if other.get(ent[g], ('', False))[1])
    say('   of those %d, a fourth HeLa screen kept out of the truth set calls %d needed' % (len(wrong), inother))
    say('   the %d the plain model names outright: %s' % (len(called), ', '.join(sym.get(ent[g], ent[g]) for g in called)))
    mark('H7 reported', True)

    # ---------------------------------------------------------------- H8 beside the minimal cell
    say('\nH8 Beside the minimal cell (experiment 57)')
    acc = sum(1 for g in cov_l if (g in fit_use) == (g in set(called))) / len(cov_l)
    allno = sum(1 for g in cov_l if g not in fit_use) / len(cov_l)
    say('   agreement gene by gene: %.0f%%. Saying "no gene is needed" would score %.0f%%, so agreement says nothing here.' % (100 * acc, 100 * allno))
    say('   the minimal cell had 91 of its 452 genes needed (20%%); HeLa has %.0f%% of these metabolic genes needed, so the two numbers are not comparable.' % (
        100 * len(fit_use) / len(cov_l)))
    mark('H8 reported', True)

    say('\nMarks: %d of %d hold' % (sum(ok for _, ok in marks), len(marks)))
    for name, ok in marks:
        say('   %-5s %s' % ('yes' if ok else 'NO', name))
    say('time in all %.0f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
