"""Pieces for experiment 64: given the genes and the shapes, can the machine find what the laboratory found?

The person, after the film of a HeLa cell dying: "now try giving it the inital position and genome data, and 3d
protein structures or non protein structures, lets see if this loop can find the info researchers used lab to do".

The film's steps rest on three kinds of laboratory knowledge: who binds whom, where an enzyme cuts, and how fast
and how much. Experiment 55 tried the first with the wave computer (docking: 0 of 4 when each shape is taken from
its own separate structure). Nothing here can reach the third. This tries the second, the one with a large public
answer sheet: WHERE THE SCISSORS CUT.

The scissors of the death pathway are the caspases. They cut a protein after one particular aspartate (D) out of
the dozens it has: caspase-8 cuts Bid after D60, caspase-3 cuts PARP after D214. Each such site was found at the
bench. The blind test: for every protein with a site the laboratory found, hand the machine only
 - the protein's sequence (the genome's part), and
 - its 3D shape as predicted by AlphaFold (AlphaFold Protein Structure Database, version 6),
hide the answer, have it rank every aspartate of the protein, and see where the laboratory's site stands.

The answer sheet: the MEROPS peptidase database's table of substrate cleavages (EMBL-EBI; Rawlings and others),
its rows for the human caspases cutting human proteins, marked physiological (cut in a folded protein, not in a
test peptide), with an aspartate before the cut. A site is kept only when the eight letters around it in MEROPS
are the eight letters at that place in the AlphaFold model.

THE SCORES, fixed here before any protein was scored. For an aspartate at place i (never the last residue), the
window is the four letters before the cut and the four after it (places i-3 to i+4, cut short at the ends).
 Using nothing from the laboratory but "a caspase cuts after an aspartate":
  FLEX  the window's mean of 100 minus AlphaFold's confidence (low confidence marks floppy, unfolded stretches);
  OPEN  minus the window's mean number of residues within 10 A (alpha-carbon to alpha-carbon): fewer neighbours,
        more exposed. Counted directly, and also by the wave computer's one correlation (the shape poured into
        2 A cells and correlated with a ball), as a check that the lens gives the same count;
  BOTH  the mean of the two ranks inside the protein. THE DECLARED SCORE.
 Using what the laboratory learned about the scissors' taste, for comparison:
  MOTIF the textbook rule from test-tube work on short peptides: one point each for glutamate three letters
        before the cut, aspartate four before, and glycine, serine or alanine just after;
  LEARNED a letter-by-letter table (which letters turn up around true sites more than around other aspartates),
        learned from the answer sheet of the practice proteins only and used on the rest;
  MOTIF+BOTH and LEARNED+BOTH: the mean of the two ranks.
 Ties are broken by a fixed draw for each protein and place.

Practice proteins are one in four by a rule on the accession (its sha256); the run is on the other three.

All our own code. AlphaFold's shapes are an input the person granted ("we got all the 3d protein shapes"); they
were learned from laboratory structures, not from cutting sites. Nothing here is new to science: that caspase
sites favour exposed, floppy loops is known (Mahrus and others 2008; Timmer and others 2009).
"""

import hashlib, math
import numpy as np

HUMAN = {'C14.001': 'caspase-1', 'C14.003': 'caspase-3', 'C14.004': 'caspase-7', 'C14.005': 'caspase-6',
         'C14.006': 'caspase-2', 'C14.007': 'caspase-4', 'C14.008': 'caspase-5', 'C14.009': 'caspase-8',
         'C14.010': 'caspase-9', 'C14.011': 'caspase-10', 'C14.018': 'caspase-14'}
THREE = {'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'His': 'H',
         'Ile': 'I', 'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W',
         'Tyr': 'Y', 'Val': 'V'}
LETTERS = 'ACDEFGHIKLMNPQRSTVWY'
BEFORE, AFTER = 3, 4            # the window: places i-3 .. i+4 (P4 to P4')
RADIUS = 10.0                   # A
CELL = 2.0                      # A, the wave computer's cells
SCORES = ('FLEX', 'OPEN', 'BOTH', 'MOTIF', 'LEARNED', 'MOTIF+BOTH', 'LEARNED+BOTH')


def practice(acc):
    """One protein in four is a practice protein, by a rule on its name."""
    return int(hashlib.sha256(acc.encode()).hexdigest()[:8], 16) % 4 == 0


def read_answers(path):
    """The answer sheet: {accession: {place: (the eight letters around it, the caspases that cut there)}}."""
    out = {}
    for line in open(path, encoding='latin-1'):
        f = [x.strip().strip("'") for x in line.rstrip('\r\n').split('\t')]
        if len(f) < 23 or f[1] not in HUMAN or f[15] != 'Homo sapiens' or f[7] != 'Asp' or f[22] != 'physiological':
            continue
        if f[13] in ('NULL', '') or f[14] in ('NULL', ''):
            continue
        around = ''.join(THREE.get(x, '-') for x in f[4:12])
        site = out.setdefault(f[13], {}).setdefault(int(f[14]), [around, set()])
        site[1].add(HUMAN[f[1]])
    return out


def read_shape(path):
    """An AlphaFold model: the sequence, the alpha-carbons, and the confidence at each residue."""
    seq, xyz, conf = [], [], []
    for line in open(path):
        if line.startswith('ATOM') and line[12:16].strip() == 'CA':
            seq.append(THREE.get(line[17:20].capitalize(), 'X'))
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            conf.append(float(line[60:66]))
    return ''.join(seq), np.array(xyz), np.array(conf)


def window_mean(v, i):
    return float(v[max(0, i - BEFORE):min(len(v), i + AFTER + 1)].mean())


def neighbours(xyz):
    """How many residues lie within RADIUS of each residue (itself counted), counted directly."""
    from scipy.spatial import cKDTree
    t = cKDTree(xyz)
    return np.array([len(x) for x in t.query_ball_point(xyz, RADIUS)], float)


def neighbours_wave(xyz):
    """The same count by one correlation, the wave computer's pass: the shape in cells, correlated with a ball."""
    lo = xyz.min(axis=0) - RADIUS - CELL
    idx = np.rint((xyz - lo) / CELL).astype(int)
    n = idx.max(axis=0) + int(RADIUS / CELL) + 2
    n = [int(2 ** math.ceil(math.log2(max(8, k)))) for k in n]
    rho = np.zeros(n)
    np.add.at(rho, tuple(idx.T), 1.0)
    ax = [np.minimum(np.arange(k), k - np.arange(k)) * CELL for k in n]
    ball = (ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2 <= RADIUS ** 2).astype(float)
    out = np.fft.irfftn(np.fft.rfftn(rho) * np.conj(np.fft.rfftn(ball)), s=n)
    return out[tuple(idx.T)], int(np.prod(n))


def places(seq):
    """Every aspartate a caspase could cut after: all of them but a last residue."""
    return [i + 1 for i, a in enumerate(seq[:-1]) if a == 'D']


def ranks(v):
    """Ranks from 0 (lowest) to 1 (highest); equal values share their mean rank."""
    v = np.asarray(v, float)
    if len(v) == 1:
        return np.array([0.5])
    order = np.argsort(v, kind='stable'); r = np.empty(len(v)); r[order] = np.arange(len(v))
    for x in np.unique(v):
        m = v == x
        r[m] = r[m].mean()
    return r / (len(v) - 1)


def motif(seq, p):
    """The textbook rule. p is the aspartate's place, counted from 1."""
    i = p - 1
    return float((i >= 2 and seq[i - 2] == 'E') + (i >= 3 and seq[i - 3] == 'D') + (i + 1 < len(seq) and seq[i + 1] in 'GSA'))


def around(seq, p):
    """The seven letters that vary around the cut: the three before the aspartate and the four after it."""
    i = p - 1
    return [seq[j] if 0 <= j < len(seq) else '-' for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3, i + 4)]


def learn(proteins):
    """The letter-by-letter table from proteins whose answers may be seen: log odds, true sites against the rest."""
    yes = np.ones((7, 20)); no = np.ones((7, 20))
    for seq, cand, true in proteins:
        for p in cand:
            t = yes if p in true else no
            for k, a in enumerate(around(seq, p)):
                if a in LETTERS:
                    t[k, LETTERS.index(a)] += 1
    return np.log(yes / yes.sum(axis=1, keepdims=True)) - np.log(no / no.sum(axis=1, keepdims=True))


def learned(table, seq, p):
    return float(sum(table[k, LETTERS.index(a)] for k, a in enumerate(around(seq, p)) if a in LETTERS))


def score_protein(acc, seq, xyz, conf, table=None, count=None):
    """Every score for every candidate place of one protein: {score name: array over the candidates}."""
    cand = places(seq)
    nb = neighbours(xyz) if count is None else count
    flex = np.array([window_mean(100.0 - conf, p - 1) for p in cand])
    open_ = np.array([-window_mean(nb, p - 1) for p in cand])
    both = (ranks(flex) + ranks(open_)) / 2
    mot = np.array([motif(seq, p) for p in cand])
    out = {'FLEX': flex, 'OPEN': open_, 'BOTH': both, 'MOTIF': mot, 'MOTIF+BOTH': (ranks(mot) + ranks(both)) / 2}
    if table is not None:
        lrn = np.array([learned(table, seq, p) for p in cand])
        out['LEARNED'] = lrn; out['LEARNED+BOTH'] = (ranks(lrn) + ranks(both)) / 2
    tie = np.random.default_rng(int(hashlib.sha256(acc.encode()).hexdigest()[:8], 16)).random(len(cand))
    return cand, out, tie


def standing(score, tie, true):
    """Where the laboratory's sites stand: the place (1 is first) of the best one, and each one's percentile
    among the protein's other aspartates (1 is above all of them, 0.5 is the middle)."""
    order = np.lexsort((tie, -np.asarray(score)))          # highest score first, ties by the fixed draw
    place = np.empty(len(order), int); place[order] = np.arange(1, len(order) + 1)
    t = np.asarray(true, bool)
    if t.all():
        return int(place[t].min()), []
    s = np.asarray(score)
    pct = [float((s[~t] < s[i]).mean() + 0.5 * (s[~t] == s[i]).mean()) for i in np.nonzero(t)[0]]
    return int(place[t].min()), pct


def by_chance(n, m, k):
    """The chance that at least one of m true places is among k drawn blind from n."""
    if k >= n:
        return 1.0
    return 1.0 - math.comb(n - m, k) / math.comb(n, k)
