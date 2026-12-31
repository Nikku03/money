"""Experiment 64: given the genes and the shapes, can the machine find what the laboratory found?

The person, after the film of a HeLa cell dying (experiments 62 and 63): "now try giving it the inital position
and genome data, and 3d protein structures or non protein structures, lets see if this loop can find the info
researchers used lab to do".

The films ran on facts taken from the bench: who binds whom, where an enzyme cuts, how fast, how much.
Experiment 55 tried the first with the wave computer (docking: no fit found when each shape came from its own
separate structure). This tries the second, which has a large public answer sheet. The death pathway's scissors,
the caspases, cut a protein after one aspartate out of the dozens it has (Bid after its 60th residue, PARP after
its 214th). The machine gets each protein's sequence (what the genome gives) and its predicted 3D shape
(AlphaFold Protein Structure Database, version 6), ranks every aspartate, and is marked against the sites the
laboratories found (the MEROPS database's table of substrate cleavages: human caspases on human proteins, marked
physiological). The scores are in cut_sites.py and were committed (eb68f81) before any protein was scored.

    python3 -I cut_sites_run.py Substrate_search.txt SHAPES_DIR [practice]

One protein in four, by a rule on its name, is a practice protein; the run is on the other three quarters, once.

Readings, fixed before the run
 C1  The sheet and the shapes: every kept site is an aspartate of the shape with the sheet's eight letters around
     it; 300 proteins or more are kept in all.
 C2  The declared score, BOTH (floppy and exposed; nothing from the bench but "after an aspartate"):
     a  its first pick is the laboratory's site at least twice as often as a blind pick;
     b  the laboratory's site is in its first three at least 1.5 times as often as blind;
     c  the laboratory's sites stand at 0.60 or higher among the protein's other aspartates (0.5 is the middle).
 C3  With the scissors' taste, which is the bench's knowledge:
     a  the taste tells more than the shape: LEARNED has more first picks right than BOTH;
     b  the shape adds to the taste when the two are mixed in equal parts (LEARNED+BOTH against LEARNED: the site
        moves up in more proteins than down, sign test p under 0.01, and first picks rise);
     c  the shape adds to the taste when the weights are fitted (FITTED against LEARNED: the site moves up in more
        proteins than down, p under 0.01, and first picks do not fall).
 C4  Reported: the bench tests saved if a protein's aspartates were tried in the machine's order.
 C5  a  The known difference in taste shows: the textbook rule, which is caspase-3's, places caspase-3's sites
        higher than caspase-6's.
     b  The shape tells more where the protein kept its shape than where the laboratory unfolded it first (the
        sites found only in the screen that cuts proteins inside a gel): BOTH's standing higher by 0.05 or more.
     c  On the folded proteins alone BOTH's first pick is right at least twice as often as a blind pick.
 C6  The wave computer's part, a check: the count of neighbours by one correlation
     a  agrees in rank with the direct count, 0.95 or more on average;
     b  leaves the laboratory's sites within 0.02 of where the direct count puts them.
 C7  Reported: where the films' own cuts stand (Bid, caspase-3, PARP, caspase-8, caspase-9, XIAP).
 C8  Reported: the cost.

Known before the run
 - Two practice passes on the 124 practice proteins (out/cut_sites_practice1.out, out/cut_sites_practice.out).
   The second: BOTH's first pick right in 16 of 124 (12.9%; blind 7.0%), in the first three 49 (39.5%; blind
   19.6%), standing 0.649. C2a, C3b, C3c and C6a did NOT hold in practice and are kept as first written.
 - A slip: the first practice pass printed C7 for all the films' proteins, six of which are in the run (Bid,
   caspase-3, PARP, caspase-8, XIAP). Their places under the scores that use nothing from the sheet were seen
   (third, fourth, third, third to fifth, third). Nothing was changed for it; the pass now holds them back.
 - Added after the first practice pass:
    FITTED. Mixing the shape and the taste in equal parts made the taste worse (the site moved down in 49
    proteins and up in 32), so a mix with fitted weights was added: a logistic fit on the practice proteins of
    the ranks of the learned taste, the floppiness and the exposure, the taste scored for each third of them by a
    table made from the other two thirds. In the second practice pass it did not beat the taste alone either.
    C5b and C5c. Split by where the answer came from, sites from large screens stood lower under BOTH than sites
    from studies of one protein (0.557 against 0.700). The largest screen on the sheet (Vidmar and others, EMBO J
    2017, doi 10.15252/embj.201796750; 268 rows, caspase-7) cuts the proteins unfolded inside a gel, so there a
    shape has nothing to say; MEROPS marks those rows physiological all the same. The second practice pass, with
    the split made that way: 0.702 where the protein kept its shape, 0.496 where it was unfolded first.
    C6b, and the first learned table of the first pass (half of the practice proteins) became three quarters.
 - The first guess that practice showed wrong: that the shape would add to the taste. And the lens's count on
   2 A cells is rougher than guessed (rank agreement 0.930, not 0.95).

Limits
 - The answer sheet is not complete. An aspartate it does not list may still be cut and never have been looked
   for, so a wrong pick may be a site nobody has found; nothing here can tell.
 - Every protein here is one the bench already showed to be cut. Whether a protein is cut at all is not asked.
 - "After an aspartate" is bench knowledge, the taste is bench knowledge (the textbook rule from test tubes, the
   learned table from a quarter of the sheet), and AlphaFold learned its shapes from laboratory structures. The
   machine did not work out the scissors' taste from the scissors' own shape: that is the energy arithmetic that
   failed in experiment 55, and the answer (DEVD) is known to whoever writes the test, so it could not be blind.
 - Low confidence in a predicted shape stands in for floppiness; alpha-carbons only; one shape a protein, alone,
   with no partner, no membrane and nothing bound. 13 proteins too long for a single model are left out.
 - One kind of fact. How fast a cut goes, how much of each protein a cell holds and in what order things happen
   (the films' numbers) are not read from a sequence or a shape here at all.
 - That caspase sites favour exposed loops is known (Mahrus and others, Cell 2008, doi
   10.1016/j.cell.2008.08.012; Timmer and others, Nat Struct Mol Biol 2009, doi 10.1038/nsmb.1668, who also found
   cuts in helices), and published predictors of cutting sites exist. Nothing here is new to science.
 - An ordinary computer did all of it; the wave computer's correlation is simulated, as a check, and the quantum
   machine has no part.
"""

import collections, hashlib, math, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cut_sites as cu

SHA = 'a42b67a58666b5a61c94bfeb92dd66dc89116ea4d7926b3131280771ac640ec2'
SCREEN = 20                      # a paper with this many rows or more on the sheet is a screen
WAVE_CELLS = 2 ** 24             # the wave count is made where the shape fits in this many cells
BLIND = 10000                    # blind orderings drawn for the chance of a count
BARS = dict(first=2.0, three=1.5, pct=0.60, wave=0.95, lens=0.02, folded=0.05)
INGEL = 'Vidmar %etal, 2017'     # the screen that cut proteins unfolded in a gel
ALL = cu.SCORES + ('FITTED',)
FILM = (('P55957', 60, 'Bid, cut by caspase-8 (the first film\'s last step)'),
        ('P42574', 175, 'caspase-3 itself, cut to wake it'),
        ('P09874', 214, 'PARP, cut by caspase-3 (the second film\'s "death")'),
        ('Q14790', 374, 'caspase-8 itself, first cut'),
        ('Q14790', 384, 'caspase-8 itself, second cut'),
        ('Q14790', 216, 'caspase-8 itself, the cut that frees it'),
        ('P55211', 315, 'caspase-9 itself'),
        ('P55211', 330, 'caspase-9, cut by caspase-3'),
        ('P98170', 242, 'XIAP, the brake, cut by caspases'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sources(path):
    """For each site, the papers behind it, and how many rows each paper has on the sheet."""
    per = collections.defaultdict(set); rows = collections.Counter()
    for line in open(path, encoding='latin-1'):
        f = [x.strip().strip("'") for x in line.rstrip('\r\n').split('\t')]
        if len(f) < 23 or f[1] not in cu.HUMAN or f[15] != 'Homo sapiens' or f[7] != 'Asp' or f[22] != 'physiological':
            continue
        if f[13] in ('NULL', '') or f[14] in ('NULL', ''):
            continue
        s = re.sub(r'\[.*', '', f[12]).strip('<%>')
        per[(f[13], int(f[14]))].add(s); rows[s] += 1
    return per, rows


def letters_match(seq, p, around):
    for k, a in enumerate(around):
        j = p - 4 + k
        if a == '-':
            continue
        if j < 0 or j >= len(seq) or seq[j] != a:
            return False
    return True


def load(answers, shapes):
    """Every protein of the sheet that has a shape and a site whose letters match it."""
    sheet = cu.read_answers(answers)
    out = []; tally = collections.Counter(); tally['proteins on the sheet'] = len(sheet)
    tally['sites on the sheet'] = sum(len(v) for v in sheet.values())
    for acc in sorted(sheet):
        path = os.path.join(shapes, acc + '.pdb')
        if not os.path.exists(path):
            tally['proteins with no shape in the archive'] += 1; continue
        seq, xyz, conf = cu.read_shape(path)
        cand = cu.places(seq)
        true = {p: v for p, v in sheet[acc].items() if p in cand and letters_match(seq, p, v[0])}
        tally['sites whose letters are not in the shape'] += len(sheet[acc]) - len(true)
        if not true:
            tally['proteins with no site left'] += 1; continue
        if len(cand) == len(true):
            tally['proteins whose every aspartate is a site'] += 1
        out.append(dict(acc=acc, seq=seq, xyz=xyz, conf=conf, cand=cand, true=true))
    tally['proteins kept'] = len(out); tally['sites kept'] = sum(len(p['true']) for p in out)
    return out, tally


def part(acc, lo, n):
    return int(hashlib.sha256(acc.encode()).hexdigest()[lo:lo + 8], 16) % n


def count_of(P):
    if 'count' not in P:
        t0 = time.time(); P['count'] = cu.neighbours(P['xyz']); P['t_direct'] = time.time() - t0
    return P['count']


def fit(train):
    """The learned table from proteins whose answers may be seen, and how much the taste, the floppiness and the
    exposure should each count: a logistic fit on those same proteins, the taste scored for each third of them
    by a table made from the other two thirds."""
    tabs = [cu.learn([(P['seq'], P['cand'], P['true']) for P in train if part(P['acc'], 16, 3) != f]) for f in range(3)]
    X = []; y = []
    for P in train:
        cand, sc, _ = cu.score_protein(P['acc'], P['seq'], P['xyz'], P['conf'], tabs[part(P['acc'], 16, 3)], count_of(P))
        X.append(np.column_stack([cu.ranks(sc['LEARNED']), cu.ranks(sc['FLEX']), cu.ranks(sc['OPEN']), np.ones(len(cand))]))
        y.append(np.array([p in P['true'] for p in cand], float))
    X = np.vstack(X); y = np.concatenate(y); w = np.zeros(4)
    for _ in range(60):
        q = 1 / (1 + np.exp(-X @ w))
        w += np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]) + 1e-3 * np.eye(4), X.T @ (y - q) - 1e-3 * w)
    return cu.learn([(P['seq'], P['cand'], P['true']) for P in train]), w[:3]


def score_all(proteins, fit_for):
    for P in proteins:
        table, w = fit_for(P)
        cand, sc, tie = cu.score_protein(P['acc'], P['seq'], P['xyz'], P['conf'], table, count_of(P))
        if table is not None:
            sc['FITTED'] = w[0] * cu.ranks(sc['LEARNED']) + w[1] * cu.ranks(sc['FLEX']) + w[2] * cu.ranks(sc['OPEN'])
        P['score'] = sc; P['tie'] = tie
        P['mask'] = np.array([p in P['true'] for p in cand])


def binom_tail(k, n):
    """The chance of k or more heads in n fair tosses."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else 1.0


def summary(proteins, name, rng, view=None, score=None):
    """view(P) gives (which candidates are looked at, which of them are true), or None to leave the protein out."""
    st = []; nc = []; m = []
    for P in proteins:
        keep, true = (np.ones(len(P['cand']), bool), P['mask']) if view is None else (view(P) or (None, None))
        if keep is None or not true[keep].any():
            continue
        v = P['score'][name] if score is None else score(P)
        st.append(cu.standing(v[keep], P['tie'][keep], true[keep])); nc.append(int(keep.sum())); m.append(int(true[keep].sum()))
    n = len(st); place = np.array([x[0] for x in st]); nc = np.array(nc); m = np.array(m)
    out = dict(n=n, place=place)
    for k in (1, 3, 5):
        hits = int((place <= k).sum())
        kk = np.minimum(k, nc)
        draws = np.zeros(BLIND, int)
        for a, b, c in zip(m, nc, kk):
            draws += rng.hypergeometric(a, b - a, c, size=BLIND) > 0 if b > a else 1
        out['top%d' % k] = hits; out['chance%d' % k] = float(draws.mean()); out['p%d' % k] = float((draws >= hits).mean())
    pct = [float(np.mean(x[1])) for x in st if x[1]]
    out['pct'] = float(np.mean(pct)); out['above'] = sum(1 for x in pct if x > 0.5); out['below'] = sum(1 for x in pct if x < 0.5)
    out['sign'] = binom_tail(out['above'], out['above'] + out['below'])
    out['tests'] = int(place.sum()); out['blind_tests'] = float(((nc + 1) / (m + 1)).sum())
    return out


def line(name, s):
    return ('   %-13s first pick right %3d of %d (%4.1f%%; blind %4.1f%%)   in the first three %3d (%4.1f%%; blind %4.1f%%)   '
            'in the first five %3d (%4.1f%%; blind %4.1f%%)   standing %.3f (%d proteins above the middle, %d below)   bench tests %d (blind %.0f)'
            % (name, s['top1'], s['n'], 100 * s['top1'] / s['n'], 100 * s['chance1'] / s['n'], s['top3'], 100 * s['top3'] / s['n'],
               100 * s['chance3'] / s['n'], s['top5'], 100 * s['top5'] / s['n'], 100 * s['chance5'] / s['n'], s['pct'], s['above'],
               s['below'], s['tests'], s['blind_tests']))


def spearman(a, b):
    ra = cu.ranks(a); rb = cu.ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    answers, shapes = sys.argv[1], sys.argv[2]
    prac = len(sys.argv) > 3 and sys.argv[3] == 'practice'
    rng = np.random.default_rng(900 if prac else 64)
    t_start = time.time(); marks = []

    def mark(tag, text, ok):
        marks.append(ok); print('   -> %s %s: %s' % (tag, text, 'HOLDS' if ok else 'DOES NOT HOLD'), flush=True)

    print('Experiment 64: where the scissors cut, from the genes and the shapes alone%s' % (' (PRACTICE, seed 900)' if prac else ' (the run, seed 64)'))
    got = sha(answers)
    print('C1 The answer sheet and the shapes')
    print('   the answer sheet (MEROPS, table of substrate cleavages): sha256 %s%s' % (got[:16], '' if got == SHA else '  NOT THE FILE DECLARED'))
    proteins, tally = load(answers, shapes)
    for k, v in tally.items():
        print('   %-45s %d' % (k, v))
    a = [P for P in proteins if cu.practice(P['acc'])]; b = [P for P in proteins if not cu.practice(P['acc'])]
    print('   practice proteins (one in four by the rule on the name): %d;  the run\'s proteins: %d' % (len(a), len(b)))
    nc = np.array([len(P['cand']) for P in proteins]); ns = np.array([len(P['true']) for P in proteins])
    print('   aspartates a protein: the middle protein has %d (from %d to %d); sites the laboratory found a protein: %.2f on average; '
          'so a blind pick is right about once in %d' % (np.median(nc), nc.min(), nc.max(), ns.mean(), round(float(np.mean(nc / ns)))))
    if prac:
        fits = [fit([P for P in a if part(P['acc'], 8, 4) != f]) for f in range(4)]
        use = a; fit_for = lambda P: fits[part(P['acc'], 8, 4)]
        print('   practice: the practice proteins in four parts; the table and the weights for each part come from the other three')
        print('   weights of the fitted score (taste, floppy, exposed), part by part: %s' % ';  '.join('%.2f %.2f %.2f' % tuple(f[1]) for f in fits))
    else:
        one = fit(a)
        use = b; fit_for = lambda P: one
        print('   the learned table and the fitted weights come from the %d practice proteins (%d sites) and are used on the run\'s proteins only'
              % (len(a), sum(len(P['true']) for P in a)))
        print('   weights of the fitted score: taste %.2f, floppy %.2f, exposed %.2f' % tuple(one[1]))
    mark('C1', 'every kept site is an aspartate of the shape with the sheet\'s letters around it, and at least 300 proteins are kept in all',
         len(proteins) >= 300 and all(P['seq'][p - 1] == 'D' for P in proteins for p in P['true']))

    t0 = time.time(); score_all(use, fit_for); t_score = time.time() - t0
    S = {k: summary(use, k, rng) for k in ALL}

    print('C2 The declared score, BOTH (floppy and exposed; nothing from the laboratory but "after an aspartate"), on %d proteins' % len(use))
    for k in ('FLEX', 'OPEN', 'BOTH'):
        print(line(k, S[k]))
    s = S['BOTH']
    print('   of %d blind orderings, the share with as many first picks right: %.4f; with as many in the first three: %.4f; sign test on the standing: p %.2g'
          % (BLIND, s['p1'], s['p3'], s['sign']))
    mark('C2a', 'the first pick is the laboratory\'s site at least %.1f times as often as a blind pick' % BARS['first'], s['top1'] >= BARS['first'] * s['chance1'])
    mark('C2b', 'the laboratory\'s site is in the first three at least %.1f times as often as blind' % BARS['three'], s['top3'] >= BARS['three'] * s['chance3'])
    mark('C2c', 'the laboratory\'s sites stand at %.2f or higher among the protein\'s other aspartates (0.5 is the middle)' % BARS['pct'], s['pct'] >= BARS['pct'])

    print('C3 With what the laboratory learned about the scissors\' taste')
    for k in ('MOTIF', 'LEARNED', 'MOTIF+BOTH', 'LEARNED+BOTH', 'FITTED'):
        print(line(k, S[k]))
    def paired(x, y):
        up = int((S[x]['place'] < S[y]['place']).sum()); dn = int((S[x]['place'] > S[y]['place']).sum())
        return up, dn, binom_tail(up, up + dn)
    up, dn, p = paired('LEARNED+BOTH', 'LEARNED')
    print('   the shape added to the learned taste in equal parts: the laboratory\'s site moved up in %d proteins and down in %d (sign test p %.2g)' % (up, dn, p))
    up2, dn2, p2 = paired('MOTIF+BOTH', 'MOTIF')
    print('   the shape added to the textbook rule in equal parts: up in %d, down in %d (p %.2g)' % (up2, dn2, p2))
    up4, dn4, p4 = paired('FITTED', 'LEARNED')
    print('   the shape added to the learned taste with fitted weights: up in %d, down in %d (p %.2g)' % (up4, dn4, p4))
    up3, dn3, p3 = paired('LEARNED', 'BOTH')
    print('   the learned taste alone against the shape alone: better in %d proteins, worse in %d (p %.2g)' % (up3, dn3, p3))
    mark('C3a', 'the taste tells more than the shape: LEARNED has more first picks right than BOTH', S['LEARNED']['top1'] > S['BOTH']['top1'])
    mark('C3b', 'the shape adds to the taste in equal parts: with it the site moves up in more proteins than down (p under 0.01) and first picks rise',
         p < 0.01 and S['LEARNED+BOTH']['top1'] > S['LEARNED']['top1'])
    mark('C3c', 'the shape adds to the taste with fitted weights: the site moves up in more proteins than down (p under 0.01) and first picks do not fall',
         p4 < 0.01 and S['FITTED']['top1'] >= S['LEARNED']['top1'])

    print('C4 The bench work it would save: testing a protein\'s aspartates one by one in the machine\'s order until a true site is met')
    for k in ('BOTH', 'MOTIF', 'LEARNED', 'FITTED'):
        print('   %-13s %5d tests for %d proteins (%.1f a protein); in blind order %.0f (%.1f a protein): %.0f%% saved'
              % (k, S[k]['tests'], S[k]['n'], S[k]['tests'] / S[k]['n'], S[k]['blind_tests'], S[k]['blind_tests'] / S[k]['n'],
                 100 * (1 - S[k]['tests'] / S[k]['blind_tests'])))
    best = max(ALL, key=lambda k: S[k]['top1'])
    print('   the best of the eight by first picks: %s, right in %d of %d (%.0f%%), so wrong in %.0f%%; its site is outside its first five in %.0f%%'
          % (best, S[best]['top1'], S[best]['n'], 100 * S[best]['top1'] / S[best]['n'], 100 - 100 * S[best]['top1'] / S[best]['n'],
             100 - 100 * S[best]['top5'] / S[best]['n']))

    print('C5 By the scissors and by how the laboratory found the site')
    per, rows = sources(answers)
    def group(pick):
        out = collections.defaultdict(list)
        for P in use:
            nt = ~P['mask']
            if not nt.any():
                continue
            for i, q in enumerate(P['cand']):
                if not P['mask'][i]:
                    continue
                for g in pick(P, q):
                    for k in ('BOTH', 'MOTIF', 'LEARNED', 'FITTED'):
                        v = P['score'][k]
                        out[(g, k)].append(float((v[nt] < v[i]).mean() + 0.5 * (v[nt] == v[i]).mean()))
        return out
    G = group(lambda P, q: P['true'][q][1])
    print('   each site\'s standing among its protein\'s aspartates that are not sites:')
    for g in sorted({k[0] for k in G}, key=lambda g: -len(G[(g, 'BOTH')])):
        if len(G[(g, 'BOTH')]) >= 5:
            print('   %-11s %4d sites   BOTH %.3f   MOTIF %.3f   LEARNED %.3f   FITTED %.3f' % (g, len(G[(g, 'BOTH')]), np.mean(G[(g, 'BOTH')]),
                  np.mean(G[(g, 'MOTIF')]), np.mean(G[(g, 'LEARNED')]), np.mean(G[(g, 'FITTED')])))
    c3 = np.mean(G[('caspase-3', 'MOTIF')]) if ('caspase-3', 'MOTIF') in G else float('nan')
    c6 = np.mean(G[('caspase-6', 'MOTIF')]) if ('caspase-6', 'MOTIF') in G else float('nan')
    mark('C5a', 'the known difference in taste shows: the textbook rule (caspase-3\'s) places caspase-3\'s sites higher than caspase-6\'s', c3 > c6)
    gel = lambda P, q: per[(P['acc'], q)] == {INGEL}
    def view(want):
        def f(P):
            g = np.array([gel(P, q) if t else False for q, t in zip(P['cand'], P['mask'])])
            true = P['mask'] & (g if want else ~g)
            return (~P['mask'] | true, true) if true.any() else None
        return f
    V = {(w, k): summary(use, k, rng, view(w)) for w in (False, True) for k in ('BOTH', 'MOTIF', 'LEARNED', 'FITTED')}
    for w, text in ((False, 'sites found on folded proteins (in cells, extracts or one protein at a time)'),
                    (True, 'sites found only in the screen that unfolds the proteins in a gel first (caspase-7)')):
        print('   %s:' % text)
        for k in ('BOTH', 'MOTIF', 'LEARNED', 'FITTED'):
            print(line(k, V[(w, k)]))
    d = V[(False, 'BOTH')]['pct'] - V[(True, 'BOTH')]['pct']
    print('   the shape\'s standing: %.3f where the protein kept its shape, %.3f where the laboratory unfolded it first (a difference of %.3f)'
          % (V[(False, 'BOTH')]['pct'], V[(True, 'BOTH')]['pct'], d))
    mark('C5b', 'the shape tells more where the protein kept its shape than where it was unfolded first, by %.2f or more' % BARS['folded'], d >= BARS['folded'])
    f = V[(False, 'BOTH')]
    mark('C5c', 'on folded proteins the shape\'s first pick is the laboratory\'s site at least %.1f times as often as a blind pick' % BARS['first'],
         f['top1'] >= BARS['first'] * f['chance1'])

    print('C6 The wave computer\'s part: the count of neighbours by one correlation (the shape in %.0f A cells against a ball), beside the direct count' % cu.CELL)
    rs = []; same = 0; t_wave = 0.0; t_dir = 0.0; cells = 0; skipped = 0; done = []
    for P in use:
        ext = P['xyz'].max(axis=0) - P['xyz'].min(axis=0) + 2 * cu.RADIUS + 3 * cu.CELL
        need = np.prod([2 ** math.ceil(math.log2(max(8, e / cu.CELL + 1))) for e in ext])
        if need > WAVE_CELLS:
            skipped += 1; continue
        t0 = time.time(); w, c = cu.neighbours_wave(P['xyz']); t_wave += time.time() - t0; t_dir += P['t_direct']; cells += c
        rs.append(spearman(w, P['count'])); done.append(P)
        P['lens'] = cu.score_protein(P['acc'], P['seq'], P['xyz'], P['conf'], None, np.rint(w))[1]['BOTH']
    A = summary(done, 'BOTH', rng); B = summary(done, 'BOTH', rng, score=lambda P: P['lens'])
    print('   %d proteins (%d too spread out for the grid): the two counts agree in rank %.3f on average (lowest %.3f)' % (len(done), skipped, np.mean(rs), min(rs)))
    print('   BOTH with the direct count: first pick right %d, in the first three %d, standing %.3f;  with the lens\'s count: %d, %d, %.3f'
          % (A['top1'], A['top3'], A['pct'], B['top1'], B['top3'], B['pct']))
    print('   time: the correlation %.1f s over %.1f million cells; the direct count %.2f s. For this job the lens is not needed.' % (t_wave, cells / 1e6, t_dir))
    mark('C6a', 'the correlation gives the direct count (rank agreement %.2f or more on average)' % BARS['wave'], np.mean(rs) >= BARS['wave'])
    mark('C6b', 'with the lens\'s count the laboratory\'s sites stand within %.2f of where the direct count puts them' % BARS['lens'], abs(A['pct'] - B['pct']) <= BARS['lens'])

    print('C7 The films\' own cuts (BOTH and MOTIF+BOTH use nothing from the sheet)')
    byacc = {P['acc']: P for P in proteins}
    for acc, q, what in FILM:
        P = byacc.get(acc)
        if P is None or q not in P['true']:
            print('   %-7s D%-4d %-52s not on the sheet or not in the shape' % (acc, q, what)); continue
        if prac and not cu.practice(acc):
            print('   %-7s D%-4d %-52s held for the run' % (acc, q, what)); continue
        if 'score' not in P:
            score_all([P], lambda Q: (None, None))
        i = P['cand'].index(q); out = []
        for k in ('FLEX', 'OPEN', 'BOTH', 'MOTIF+BOTH'):
            order = np.lexsort((P['tie'], -P['score'][k])); out.append('%s %d' % (k, int(np.nonzero(order == i)[0][0]) + 1))
        print('   %-7s D%-4d %-52s place among %3d aspartates: %s   (%s)' % (acc, q, what, len(P['cand']), ',  '.join(out),
              'a practice protein' if cu.practice(acc) else 'in the run'))

    print('C8 The cost')
    print('   scoring %d proteins took %.1f s on one core; the whole pass %.0f s. The answer sheet took laboratories about twenty-five years.'
          % (len(use), t_score, time.time() - t_start))
    print('Marks: %d of %d hold' % (sum(marks), len(marks)))


if __name__ == '__main__':
    main()
