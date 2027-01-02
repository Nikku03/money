"""One living cell of JCVI-syn3A, second by second: our own re-write of the published whole-cell model
(quantum machine thread, experiment 58, not trading). Used by cell_time_run.py; the parts come from cell_parts.py.

The model is Thornburg et al., Cell 185:345 (2022); nothing here is new to science. What the cell does each second:

  genes      every gene is read into messages (RNA), every message is read into proteins or broken down, membrane
             proteins are put into the membrane: one event at a time, by chance (Gillespie's exact method), about
             15 to 40 events a second;
  DNA        the DnaA protein gathers at the origin, a filament of 30 forms, then two forks copy the chromosome gene
             by gene in both directions; a finished copy opens two new origins (also by chance, the same method);
  chemistry  175 reactions (sugar to energy, nucleotides, lipids, cofactors, transport) plus the loading of amino
             acids onto transfer RNAs, as rate equations solved for the same second (LSODA, with our own derivatives);
  bills      what the gene events used (ATP, GTP, the four RNA letters, the four DNA letters, amino acids) is taken
             from the pools; what cannot be paid is carried over;
  growth     the membrane's area is its lipids and membrane proteins, the cell is a sphere of that area, and the
             volume stops growing at twice the start (the model has no division).
  Every minute the speed of reading each gene and each message is set again from the pools as they are.

Differences from the authors' program, all ours:
  - their loading of transfer RNAs is followed molecule by molecule; here the same steps with the same constants are
    rate equations inside the chemistry, and the amino acids the ribosomes used in a second are owed evenly through
    that second;
  - amounts stay real numbers (theirs are rounded to whole molecules every second);
  - a second or third origin is a separate small machine here (theirs: counts of shared species; the same thing
    unless two finish within the same cycle);
  - the solver's tolerances are ours (relative 1e-5, absolute 0.01 molecule).
"""
import re, csv, ast, math, numpy as np
import scipy.sparse as sps
from scipy.integrate import odeint
import cell_parts as met
from cell_parts import NA, V0

STD = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'; B4 = 'TCAG'
CODON = {a + b + c: STD[16 * i + 4 * j + k] for i, a in enumerate(B4) for j, b in enumerate(B4) for k, c in enumerate(B4)}
CODON['TGA'] = 'W'                                   # the mycoplasmas' genetic code: TGA is tryptophan, not stop
COMP = str.maketrans('ACGT', 'TGCA')
AA = 'ARNDCEQGHILKMFPSTWYV'
AA3 = dict(zip(AA, ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLU', 'GLN', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']))
AREA = {'M_clpn_c': 0.4, 'M_chsterol_c': 0.35, 'M_sm_c': 0.45, 'M_pc_c': 0.55, 'M_pg_c': 0.6, 'M_galfur12dgr_c': 0.6, 'M_12dgr_c': 0.5, 'M_pa_c': 0.5, 'M_cdpdag_c': 0.5}   # nm2 a lipid
F0 = 1000.0 / (NA * V0)                              # mM per molecule in the starting volume
NTP0 = dict(A=1.04, U=0.68, C=0.34, G=0.68); DNTP0 = dict(A=0.018, T=0.022, C=0.012, G=0.007)   # the first minute's fixed levels, mM
LAST = 'JCVISYN3A_0421'                              # the gene whose copying ends a round in the authors' program

def genome(path):
    """The genome file read by hand: the sequence, and for every feature its kind, name, place and strand."""
    t = open(path).read(); seq = re.sub(r'[^acgtn]', '', t[t.index('\nORIGIN') + 7:].lower()).upper(); feats = []
    for blk in re.split(r'\n     (?=\S)', t[t.index('\nFEATURES'):t.index('\nORIGIN')])[1:]:
        loc = blk.split()[1]; nums = [int(x) for x in re.findall(r'\d+', loc.split('/')[0])]; tag = re.search(r'/locus_tag="([^"]+)"', blk)
        feats.append(dict(kind=blk.split()[0], tag=tag.group(1) if tag else None, start=min(nums) - 1, end=max(nums), minus='complement' in loc, product='/product=' in blk, protein='/protein_id=' in blk))
    return seq, feats
def rna_of(seq, f):
    s = seq[f['start']:f['end']]; return (s.translate(COMP)[::-1] if f['minus'] else s).replace('T', 'U')
def protein_of(rna):
    d = rna.replace('U', 'T'); return ''.join(CODON.get(d[i:i + 3], 'X') for i in range(0, len(d) - len(d) % 3, 3))
def load(B):
    """Everything read from the authors' folder once: the tables, the special reactions, the genome, small lists."""
    D = B + 'model_data/'; d = met.Data(D); T = met.special(B + 'program/'); seq, feats = genome(D + 'syn3A.gb')
    rows = lambda fn: [r for r in csv.DictReader(open(D + fn))]
    tree = ast.parse(open(B + 'program/in_out.py').read())      # read as text; nothing of it is run
    memlist = [e.value for st in tree.body if isinstance(st, ast.Assign) and getattr(st.targets[0], 'id', '') == 'memProtList' for e in st.value.elts]
    return dict(d=d, T=T, seq=seq, feats=feats, named=met.named_proteins(d), mem={r['gene'] for r in rows('membrane_protein_metabolites.csv')},
                ribo={r['gene']: r['species'] for r in rows('ribo_protein_metabolites.csv')}, mrna0={r['LocusTag']: float(r['Count']) for r in rows('mRNA_counts.csv')},
                trna=rows('trna_metabolites_synthase.csv'), rrna=[[r['gene'] for r in rows(fn)] for fn in ('rrna_metabolites_1.csv', 'rrna_metabolites_2.csv')], memlist=memlist)

class Cell:
    def __init__(s, P, seed, block=None):
        """P: what load() returned. block: {reaction: share of its enzyme's speed taken away}, the stand-in for a drug."""
        s.rng = np.random.default_rng(seed); d = s.d = P['d']; s.M = met.Metab(d, P['T']); s.seq, s.feats = P['seq'], P['feats']; named = s.named = P['named']
        for rid, share in (block or {}).items():
            i = s.M.order.index(rid); assert i < s.M.nE; s.M.kF[i] *= 1 - share; s.M.kR[i] *= 1 - share
        # ---- protein genes
        G = []
        for f in s.feats:
            if f['kind'] != 'CDS' or not f['protein']: continue
            mm = 'MMSYN1_' + f['tag'].split('_')[1]; rna = rna_of(s.seq, f); aa = protein_of(rna)
            forms = [sp for sp, (g, new, fr) in named.items() if g == mm]; new = [sp for sp, (g, nw, fr) in named.items() if g == mm and nw]
            G.append(dict(tag=f['tag'], mm=mm, rna=rna, aa=aa, n0=d.ptn_count(mm), species=new[0] if new else P['ribo'].get(mm, 'M_PTN_' + f['tag'] + '_c'), forms=forms,
                          membrane=mm in P['mem'], ribo=mm in P['ribo'], m0=P['mrna0'].get(f['tag'], 0.0)))
        s.G = G; nG = s.nG = len(G); s.gix = {g['tag']: i for i, g in enumerate(G)}
        s.len_nt = np.array([len(g['rna']) for g in G]); s.len_aa = np.array([len(g['aa']) for g in G])
        s.base = np.array([[g['rna'].count(b) for b in 'AUCG'] for g in G]); s.first2 = [(g['rna'][0], g['rna'][1]) for g in G]
        s.aac = np.array([[g['aa'].count(a) for a in AA] for g in G])
        s.aacost = s.aac.copy(); s.aacost[:, AA.index('M')] = np.maximum(0, s.aacost[:, AA.index('M')] - 1)       # the first one is paid as formyl-methionine
        pol = 0.155 * 187 / 493 * 20; isribo = np.array([g['ribo'] for g in G]); n0 = np.array([g['n0'] for g in G], dtype=float)
        s.kcat_trsc = np.where(isribo, pol * 500 / 180, np.minimum(pol * n0 / 180, 180.0)); s.n0 = n0
        s.k_deg = (18 / 452) * 88 / s.len_nt; s.k_tloc = np.where([g['membrane'] for g in G], 50.0 / s.len_aa, 0.0)
        s.ribo_num = np.minimum(15, np.maximum(1, np.round(s.len_nt / 125 - 1)))
        # ---- RNA genes: transfer RNA (one reaction a gene) and the two ribosomal operons
        s.trna = [dict(r) for r in P['trna']]; rnaf = {f['tag']: f for f in s.feats if f['kind'] in ('tRNA', 'rRNA')}
        for r in s.trna: r['tag'] = 'JCVISYN3A_' + r['gene'].split('_')[1]; r['rna'] = rna_of(s.seq, rnaf[r['tag']])
        s.R = [dict(tag=r['tag'], rna=r['rna'], kcat=0.155 * 187 / 493 * 25, product=r['uncharged']) for r in s.trna]
        for tags in P['rrna']:
            lo = min(rnaf[t]['start'] for t in tags); hi = max(rnaf[t]['end'] for t in tags)
            s.R.append(dict(tag=tags[0], rna=s.seq[lo:hi].translate(COMP)[::-1].replace('T', 'U'), kcat=170.0, product=None))
        s.rbase = np.array([[r['rna'].count(b) for b in 'AUCG'] for r in s.R]); s.rlen = np.array([len(r['rna']) for r in s.R]); s.rfirst2 = [(r['rna'][0], r['rna'][1]) for r in s.R]
        s.build_charging()
        # ---- starting amounts (molecules)
        s.V = V0; s.SA = 231875 + 270956; s.f = F0
        c0, _ = s.M.start(); s.y = np.zeros(len(s.names)); s.y[:s.M.n] = c0 / F0
        for sp, (g, new, fr) in named.items():
            if sp in s.ix: s.y[s.ix[sp]] = int(fr * d.ptn_count(g))
        for sp, v in s.y0_extra.items(): s.y[s.ix[sp]] = v
        s.y = np.round(s.y)
        s.prot = {g['species']: float(int(g['n0'])) for g in G if g['species'] not in s.ix and not g['forms']}; s.cyto = np.zeros(nG); s.made = np.zeros(nG)
        s.dnaa = float(int(d.ptn_count('MMSYN1_0001')))
        s.mrna = np.array([s.rng.poisson(g['m0'] if g['m0'] > 0 else 0.001) for g in G], dtype=float); s.copies = np.ones(nG); s.rcopies = np.ones(len(s.R))
        s.rtol = 1e-5; s.atol = 1e-2; s.rrna_made = 0; s.t = 0; s.unpaid = {}; s.tot = {}; s.memlist = P['memlist']
        s.cum = np.zeros(len(s.M.order)); s.flux = np.zeros(len(s.M.order)); s.charge_cum = 0.0
        s.build_replication(); s.update_rates()
    # ------------------------------------------------------------------------------------------------------------
    def build_charging(s):
        """Loading amino acids onto transfer RNAs: the authors' steps and constants, as mass-action rate equations."""
        M = s.M; names = list(M.names); ix = dict(M.ix); mass = []; y0 = {}
        def sp(name, v0=None):
            if name not in ix: ix[name] = len(names); names.append(name)
            if v0 is not None: y0[name] = y0.get(name, 0) + v0
            return ix[name]
        s.synth = {}; done = set(); s.charged = {}; s.payer = {}; s.cplx = {}
        for r in s.trna:
            un, ch, aa, syn = r['uncharged'], r['charged'], r['AA'], r['synthase']; sp(un, 40); sp(ch, 160)      # 5,800 transfer RNAs over 29 genes, four fifths loaded
            if un in done: continue
            done.add(un)
            if 'GLN' not in syn:
                E = 'M_PTN_' + syn + '_c'; s.synth[E] = 'MMSYN1_' + syn.split('_')[1]; a1, a2, a3 = syn + '_ATP', syn + '_ATP_AA', syn + '_ATP_AA_tRNA'; cost = ch.split('trna')[0][2:].upper() + '_cost'
                s.cplx.setdefault(E, []).extend([a1, a2, a3])
                mass += [((sp('M_atp_c'), sp(E)), 0.01, {'M_atp_c': -1, E: -1, a1: 1}), ((sp(aa), sp(a1)), 0.01, {aa: -1, a1: -1, a2: 1}), ((sp(a2), sp(un)), 0.1, {a2: -1, un: -1, a3: 1}),
                         ((sp(a3),), 30.0, {a3: -1, ch: 1, 'M_amp_c': 1, 'M_ppi_c': 1, E: 1}), ((sp(ch), sp(cost)), 100.0, {ch: -1, cost: -1, un: 1})]
                s.charged[aa] = ch; s.payer[cost] = (ch, un)
            else:                         # glutamine: glutamate is loaded first, then changed on the transfer RNA
                syn = 'JCVISYN3A_0126'; E = 'M_PTN_' + syn + '_c'; a2 = syn + '_ATP_AA'; a3 = a2 + '_tRNAgln'; H = 'M_PTN_JCVISYN3A_0689_c'; s.synth[H] = 'MMSYN1_0689'; gg = 'M_glutrnagln_c'
                e1, e2, e3, e4 = 'glutrnagln_enz', 'glutrnagln_enz_atp', 'glutrnagln_enz_atp_gln', 'glutrnagln_enz_atp_asn'; s.cplx.setdefault(E, []).append(a3); s.cplx[H] = [e1, e2, e3, e4]
                mass += [((sp(a2), sp('M_trnagln_c')), 0.1, {a2: -1, 'M_trnagln_c': -1, a3: 1}), ((sp(a3),), 30.0, {a3: -1, gg: 1, 'M_amp_c': 1, 'M_ppi_c': 1, E: 1}),
                         ((sp(gg), sp(H)), 0.1, {gg: -1, H: -1, e1: 1}), ((sp(e1), sp('M_atp_c')), 0.01, {e1: -1, 'M_atp_c': -1, e2: 1}), ((sp(e2), sp('M_gln__L_c')), 0.01, {e2: -1, 'M_gln__L_c': -1, e3: 1}),
                         ((sp(e3),), 30.0, {e3: -1, 'M_glntrna_c': 1, 'M_glu__L_c': 1, 'M_adp_c': 1, 'M_pi_c': 1, H: 1}), ((sp(e2), sp('M_asn__L_c')), 0.001, {e2: -1, 'M_asn__L_c': -1, e4: 1}),
                         ((sp(e4),), 30.0, {e4: -1, 'M_glntrna_c': 1, 'M_asp__L_c': 1, 'M_adp_c': 1, 'M_pi_c': 1, H: 1}),
                         ((sp('M_glntrna_c'), sp('GLN_cost')), 100.0, {'M_glntrna_c': -1, 'GLN_cost': -1, 'M_trnagln_c': 1})]
                s.charged[aa] = 'M_glntrna_c'; s.payer['GLN_cost'] = ('M_glntrna_c', 'M_trnagln_c')
        for E, mm in s.synth.items(): y0[E] = s.d.ptn_count(mm)
        y0['M_fmettrna_c'] = 10; y0['M_glutrnagln_c'] = 10
        s.names = names; s.ix = ix; s.y0_extra = y0; n = len(names)
        s.mi = np.array([m[0][0] for m in mass]); s.mj = np.array([m[0][1] if len(m[0]) > 1 else -1 for m in mass]); s.mk = np.array([m[1] for m in mass]); s.msecond = s.mj >= 0
        Nm = np.zeros((n, len(mass)))
        for j, m in enumerate(mass):
            for a, v in m[2].items(): Nm[ix[a], j] += v
        Nfull = np.zeros((n, M.N.shape[1])); Nfull[:M.n] = M.N
        s.Nsp = sps.csr_matrix(Nfull); s.Nmsp = sps.csr_matrix(Nm); s.jr, s.jm = np.nonzero(Nm); s.jv = Nm[s.jr, s.jm]; k2 = s.msecond[s.jm]; s.jr2, s.jm2, s.jv2 = s.jr[k2], s.jm[k2], s.jv[k2]
        s.costorder = [AA3[a] + '_cost' for a in AA]; s.costix = np.array([ix[c] for c in s.costorder]); s.src = np.zeros(n); s.atpuse = np.array([1.0 if (m[2].get('M_amp_c') or m[2].get('M_adp_c')) else 0.0 for m in mass])   # steps that spend an ATP
    def mass(s, y): return s.mk * y[s.mi] * np.where(s.msecond, y[s.mj], 1.0)
    def rhs(s, y, t):
        """Molecules a second for every substance: the 175 reactions of the chemistry and the loading of transfer RNAs."""
        return s.Nsp @ (s.M.rates(y[:s.M.n] * s.f) / s.f) + s.Nmsp @ s.mass(y) + s.src
    def jac(s, y, t):
        n = s.M.n; J = np.zeros((len(y), len(y))); J[:, :n] = s.Nsp @ s.M.drates(y[:n] * s.f)
        np.add.at(J, (s.jr, s.mi[s.jm]), s.jv * (s.mk * np.where(s.msecond, y[s.mj], 1.0))[s.jm]); np.add.at(J, (s.jr2, s.mj[s.jm2]), s.jv2 * (s.mk * y[s.mi])[s.jm2])
        return J
    # ------------------------------------------------------------------------------------------------------------
    def build_replication(s):
        """The two arms of the chromosome as lists of stretches, each ending at a gene; and the origin's machine."""
        prod = [f for f in s.feats if f['product'] and f['kind'] != 'gene']; half = len(s.seq) / 2; arms = [[], []]; pos = 0
        for f in prod:                                    # clockwise from the origin
            if f['start'] < half: arms[0].append((f['tag'], s.seq[pos:f['end']])); pos = f['end']
        pos = 543086
        for f in reversed([f for f in prod if f['start'] > half]):    # the other way round, from the far end
            arms[1].append((f['tag'], s.seq[f['start']:pos])); pos = f['start']
        s.armtag = [[t for t, _ in a] for a in arms]; s.armn = [np.array([len(q) for _, q in a], dtype=float) for a in arms]
        s.armc = [np.array([[q.count(b) for b in 'ACGT'] for _, q in a], dtype=float) for a in arms]
        row = {g['tag']: ('p', i) for i, g in enumerate(s.G)}; row.update({r['tag']: ('r', i) for i, r in enumerate(s.R)}); s.armrow = [[row.get(t) for t in a] for a in s.armtag]
        s.kh, s.kl, s.kon, s.koff = 7800 * F0, 35 * F0, 100 * F0, 0.55
        s.ha = 16; s.origins = [dict(stage=0, fil=0, kon=s.kon, rel=0)]; s.tok = [1, 1]; s.ini = [0, 0]; s.runs = []
        s.t_fire = []; s.t_done = []; s.bp_done = 0.0; s.rep_what = []
    def rep_rates(s):
        D = s.dnaa; what = [('ha',)]; a = [s.ha * D * s.kh]
        for i, o in enumerate(s.origins):
            st = o['stage']
            if st == 0: what.append(('bind', i)); a.append(D * s.kh)                  # the origin's strong site
            elif st in (1, 2): what.append(('bind', i)); a.append(D * s.kl)           # its two weak sites, in turn
            elif st == 3:                                                             # the filament: on and off
                what.append(('on', i)); a.append(D * o['kon'])
                if o['fil'] >= 1: what.append(('off', i)); a.append(s.koff)
            elif o['rel'] > 0: what.append(('hel', i)); a.append(600.0)               # the helicase clears it
        for arm in (0, 1):
            if s.tok[arm] and s.ini[arm]: what.append(('start', arm)); a.append(s.karm[arm][0] * s.tok[arm] * s.ini[arm])
        for r, (arm, pos) in enumerate(s.runs): what.append(('run', r)); a.append(s.karm[arm][pos])
        s.rep_what = what; return a
    def fork_step(s, arm, pos, cost):
        n = s.armn[arm][pos]; c = s.armc[arm][pos]; s.bp_done += n; cost['ATP_DNArep'] += n; at = c[0] + c[3]; gc = c[1] + c[2]
        cost['dATP'] += at; cost['dTTP'] += at; cost['dGTP'] += gc; cost['dCTP'] += gc
        w = s.armrow[arm][pos]
        if w and w[0] == 'p': s.copies[w[1]] += 1
        elif w: s.rcopies[w[1]] += 1
        if s.armtag[arm][pos] == LAST:           # a round is finished: two chromosomes, two new origins, 16 new strong sites
            s.tok[0] += 2; s.tok[1] += 2; s.ha += 16; s.t_done.append(s.t + s.tau)
            s.origins += [dict(stage=0, fil=0, kon=s.kon / 2, rel=0), dict(stage=0, fil=0, kon=s.kon / 2, rel=0)]
    def rep_fire(s, j, cost):
        w = s.rep_what[j]; k = w[0]
        if k == 'ha': s.ha -= 1; s.dnaa -= 1
        elif k == 'bind': s.origins[w[1]]['stage'] += 1; s.dnaa -= 1
        elif k == 'on':
            o = s.origins[w[1]]; o['fil'] += 1; s.dnaa -= 1
            if o['fil'] == 30: o['stage'] = 4; o['rel'] = 30; s.ini[0] += 1; s.ini[1] += 1; s.t_fire.append(s.t + s.tau)
        elif k == 'off': s.origins[w[1]]['fil'] -= 1; s.dnaa += 1
        elif k == 'hel': s.origins[w[1]]['rel'] -= 1; s.dnaa += 1
        elif k == 'start': s.tok[w[1]] -= 1; s.ini[w[1]] -= 1; s.fork_step(w[1], 0, cost); s.runs.append([w[1], 1])
        else:
            r = s.runs[w[1]]; s.fork_step(r[0], r[1], cost); r[1] += 1
            if r[1] >= len(s.armtag[r[0]]): s.runs.pop(w[1])
    # ------------------------------------------------------------------------------------------------------------
    def conc(s, name): return max(1.0, s.y[s.ix[name]]) * s.f
    def update_rates(s):
        """The speed of reading each gene and each message and of copying DNA, from the pools as they are now.
        In the first minute the authors' program uses fixed levels instead; so does this."""
        s.f = 1000.0 / (NA * s.V); start = s.t < 60; Kd = 0.1; K0 = 1e-4; pol = 187 * F0
        ntp = NTP0 if start else dict(A=s.conc('M_atp_c'), U=s.conc('M_utp_c'), C=s.conc('M_ctp_c'), G=s.conc('M_gtp_c'))
        def trsc(kcat, base, first2, n):
            # the authors' own bookkeeping, kept as it is: A with ATP, the count of C with UTP, of G with CTP, of U with GTP
            nm = base[:, 0] * Kd / ntp['A'] + base[:, 3] * Kd / ntp['C'] + base[:, 2] * Kd / ntp['U'] + base[:, 1] * Kd / ntp['G']
            return kcat / ((1 + K0 / pol) * Kd ** 2 / np.array([ntp[a] * ntp[b] for a, b in first2]) + nm + n - 1)
        s.k_trsc = trsc(s.kcat_trsc, s.base, s.first2, s.len_nt); s.k_rtrsc = trsc(np.array([r['kcat'] for r in s.R]), s.rbase, s.rfirst2, s.rlen)
        rK0 = 4 * 25e-6; ribo = 503 * F0
        if start: rKd = 1e-4; ct = np.full(20, 150 * F0); fm = 150 * F0; kcat = np.where(s.ribo_num > 1, s.ribo_num * 0.25 * 12 + 0.25 * 12, 0.45 * 12)
        else: rKd = 1e-3; ct = np.array([s.conc(s.charged['M_' + {'G': 'gly'}.get(a, AA3[a].lower() + '__L') + '_c']) for a in AA]); fm = s.conc('M_fmettrna_c'); kcat = np.where(s.ribo_num > 1, s.ribo_num * 0.25 * 12 + 0.2 * 12, 0.45 * 12)
        s.k_tl = kcat / ((1 + rK0 / ribo) * rKd ** 2 / fm ** 2 + (s.aac * (rKd / ct)).sum(1) + s.len_aa - 1)
        dn = DNTP0 if start else dict(A=s.conc('M_datp_c'), T=s.conc('M_dttp_c'), C=s.conc('M_dctp_c'), G=s.conc('M_dgtp_c')); KD = 0.001; s.karm = []
        for arm in (0, 1):
            c = s.armc[arm]; first = np.zeros(len(c)); first[0] = (1 + 0.26e-3 / (35 * F0)) * KD ** 2 / dn['A'] / dn['T']
            s.karm.append(100.0 / (first + c[:, 0] * KD / dn['A'] + c[:, 1] * KD / dn['C'] + c[:, 2] * KD / dn['G'] + c[:, 3] * KD / dn['T'] + s.armn[arm] - 1))
    def rates_now(s): return np.concatenate([s.k_trsc * s.copies, s.k_deg * s.mrna, s.k_tl * s.mrna, s.k_tloc * s.cyto, s.k_rtrsc * s.rcopies, s.rep_rates()])
    def step(s):
        """One second of the cell."""
        if s.t % 60 == 0: s.update_rates()
        rng = s.rng; nG = s.nG; ev = 0; s.tau = 0.0; ntp = np.zeros(4); nmp = np.zeros(4); aacost = np.zeros(20)
        cost = dict(ATP_trsc=0.0, ATP_mRNAdeg=0.0, ATP_translat=0.0, ATP_transloc=0.0, ATP_DNArep=0.0, dATP=0.0, dTTP=0.0, dGTP=0.0, dCTP=0.0, FMET=0.0)
        a = s.rates_now(); o1, o2, o3, o4, o5 = nG, 2 * nG, 3 * nG, 4 * nG, 4 * nG + len(s.R)
        while True:                                   # the gene and DNA events of this second, one at a time
            tot = a.sum()
            if tot <= 0: break
            s.tau += rng.exponential(1.0 / tot)
            if s.tau > 1.0: break
            j = min(int(np.searchsorted(np.cumsum(a), rng.random() * tot)), len(a) - 1); ev += 1
            if j < o1:                                # a gene is read: one message more
                g = j; s.mrna[g] += 1; cost['ATP_trsc'] += s.len_nt[g]; ntp += s.base[g]; a[o1 + g] = s.k_deg[g] * s.mrna[g]; a[o2 + g] = s.k_tl[g] * s.mrna[g]
            elif j < o2:                              # a message is broken down
                g = j - o1; s.mrna[g] -= 1; cost['ATP_mRNAdeg'] += s.len_nt[g]; nmp += s.base[g]; a[o1 + g] = s.k_deg[g] * s.mrna[g]; a[o2 + g] = s.k_tl[g] * s.mrna[g]
            elif j < o3:                              # a message is read: one protein more
                g = j - o2; cost['ATP_translat'] += 2 * s.len_aa[g]; aacost += s.aacost[g]; cost['FMET'] += 1; s.made[g] += 1
                if s.G[g]['membrane']: s.cyto[g] += 1; a[o3 + g] = s.k_tloc[g] * s.cyto[g]
                else: s.add_protein(s.G[g])
            elif j < o4:                              # a membrane protein is put into the membrane
                g = j - o3; s.cyto[g] -= 1; a[o3 + g] = s.k_tloc[g] * s.cyto[g]; cost['ATP_transloc'] += int(s.len_aa[g] / 10); s.add_protein(s.G[g])
            elif j < o5:                              # a transfer RNA gene or a ribosomal operon is read
                r = j - o4; R = s.R[r]; cost['ATP_trsc'] += s.rlen[r]; ntp += s.rbase[r]
                if R['product']: s.y[s.ix[R['product']]] += 1
                else: s.rrna_made += 1
            else: s.rep_fire(j - o5, cost); a = s.rates_now()
        def pay(key, amount, src, dst=()):
            due = amount + s.unpaid.get(key, 0.0); p = min(due, s.y[s.ix[src]]); s.y[s.ix[src]] -= p; s.unpaid[key] = due - p
            for m in dst: s.y[s.ix[m]] += p
        s.src[s.costix] = aacost                      # the amino acids used: owed to the loaded transfer RNAs, evenly through the second
        # ---- the chemistry for the same second
        s.M.enzymes(s.protein_view(), s.V); s.f = 1000.0 / (NA * s.V)
        s.y = np.maximum(odeint(s.rhs, s.y, [0.0, 1.0], Dfun=s.jac, rtol=s.rtol, atol=s.atol, mxstep=20000)[-1], 0.0)
        s.flux = s.M.rates(s.y[:s.M.n] * s.f); s.cum += s.flux / s.f; s.charge_cum += (s.mass(s.y) * s.atpuse).sum()
        # ---- the bills of the second, paid from the pools (what cannot be paid is carried over)
        pay('translat', cost['ATP_translat'], 'M_gtp_c', ('M_gdp_c', 'M_pi_c'))
        for k in ('ATP_trsc', 'ATP_mRNAdeg', 'ATP_DNArep', 'ATP_transloc'): pay(k, cost[k], 'M_atp_c', ('M_adp_c', 'M_pi_c'))
        for i, m in enumerate(('M_atp_c', 'M_utp_c', 'M_ctp_c', 'M_gtp_c')): pay('ntp' + m, ntp[i], m, ('M_ppi_c',))
        for k, m in (('dATP', 'M_datp_c'), ('dTTP', 'M_dttp_c'), ('dCTP', 'M_dctp_c'), ('dGTP', 'M_dgtp_c')): pay(k, cost[k], m, ('M_ppi_c',))
        for i, m in enumerate(('M_amp_c', 'M_ump_c', 'M_cmp_c', 'M_gmp_c')): s.y[s.ix[m]] += nmp[i]
        pay('fmet', cost['FMET'], 'M_fmettrna_c', ('M_trnamet_c',))
        for k, v in cost.items(): s.tot[k] = s.tot.get(k, 0.0) + v
        for i, b in enumerate('AUCG'): s.tot['NTP_' + b] = s.tot.get('NTP_' + b, 0.0) + ntp[i]
        s.tot['aa'] = s.tot.get('aa', 0.0) + aacost.sum() + cost['FMET']; s.tot['events'] = s.tot.get('events', 0) + ev
        # ---- the membrane, and with it the size of the cell
        lip = sum(s.y[s.ix[m]] * a for m, a in AREA.items()) * 0.513; pv = s.prot
        memb = sum(pv.get('M_PTN_' + t + '_c', 0.0) for t in s.memlist if t != 'JCVISYN3A_0779') + s.y[s.ix['ptsg']] + s.y[s.ix['ptsg_P']]
        s.SA = int(round(lip)) + int(memb * 28.0); r = math.sqrt(s.SA / 4 / math.pi) * 1e-9; s.V = min((4 / 3) * math.pi * r ** 3 * 1000, 6.70e-17)
        s.t += 1
    def add_protein(s, G):
        sp = G['species']
        if sp == 'M_DnaA_c': s.dnaa += 1
        elif sp in s.ix: s.y[s.ix[sp]] += 1
        else: s.prot[sp] += 1
    def protein_view(s):
        v = dict(s.prot)
        for E in s.synth: v[E] = s.y[s.ix[E]]
        return v
    def unpaid_total(s): return sum(s.unpaid.values()) + sum(s.y[s.ix[c]] for c in s.costorder)
