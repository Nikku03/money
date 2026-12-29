"""Pieces for experiment 61: a human cancer cell (HeLa) as a balance sheet.

The same question as experiment 57, one step up in size: given a cell's chemistry written down as reactions,
which of its genes can it not live without? For the minimal cell the answer matched the laboratory 88% of the
time. HeLa is a human cell with about 20,000 genes; its metabolism alone is 10,600 reactions.

Everything here is public: the model is Recon3D (BiGG Models), the gene activity is one column of the Expression
Atlas table E-MTAB-2770, and the truth is the HeLa CRISPR screens collected by BioGRID ORCS. Nothing is new to
science: flux balance analysis, gene-protein-reaction rules and single-gene deletion are textbook.

HeLa cells come from a tumour taken from Henrietta Lacks in 1951 without her knowledge or consent. The data used
here is public, aggregate and about the cell line's chemistry, nothing about a person.
"""

import ast, gzip, hashlib, os, re, csv
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

SHA = {
    'Recon3D.json': '',          # filled by the runner from the file it reads; see note in the runner
}

# ---------------------------------------------------------------- the medium
# A defined cell-culture medium, as BiGG exchange names: DMEM's sugar, amino acids, vitamins and salts, plus what
# the serum brings (the non-essential amino acids, a fat, cholesterol). Fixed before the run.
MEDIUM = [
    'EX_glc__D_e', 'EX_pyr_e',
    'EX_ala__L_e', 'EX_arg__L_e', 'EX_asn__L_e', 'EX_asp__L_e', 'EX_cys__L_e', 'EX_gln__L_e', 'EX_glu__L_e',
    'EX_gly_e', 'EX_his__L_e', 'EX_ile__L_e', 'EX_leu__L_e', 'EX_lys__L_e', 'EX_met__L_e', 'EX_phe__L_e',
    'EX_pro__L_e', 'EX_ser__L_e', 'EX_thr__L_e', 'EX_trp__L_e', 'EX_tyr__L_e', 'EX_val__L_e',
    'EX_chol_e', 'EX_fol_e', 'EX_inost_e', 'EX_ncam_e', 'EX_pnto__R_e', 'EX_pydxn_e', 'EX_ribflv_e', 'EX_thm_e',
    'EX_btn_e', 'EX_lipoate_e',
    'EX_o2_e', 'EX_h2o_e', 'EX_pi_e', 'EX_so4_e', 'EX_h_e', 'EX_k_e', 'EX_na1_e', 'EX_fe2_e', 'EX_fe3_e',
    'EX_i_e', 'EX_hco3_e', 'EX_nh4_e',
    'EX_lnlc_e', 'EX_hdca_e', 'EX_ocdca_e', 'EX_chsterol_e',
]
BIG = 1000.0            # the model's own "no limit"
UPTAKE = 10.0           # how fast one medium substance may come in (in the model's units)
CARBON = 'EX_glc__D_e'  # the sugar, allowed faster
CARBON_RATE = 20.0
BIOMASS = 'BIOMASS_reaction'
FREE_DEMAND = ('DM_avite1_c', 'DM_thmpp_c', 'DM_thmtp_c')   # three demands the file leaves open as free sources


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the model
class Model:
    """Recon3D as numbers: who makes what, how fast each reaction may run, and which genes it needs."""

    def __init__(self, path):
        import json
        m = json.load(open(path))
        self.rid = [r['id'] for r in m['reactions']]
        self.index = {r: i for i, r in enumerate(self.rid)}
        self.mid = [x['id'] for x in m['metabolites']]
        mi = {x: i for i, x in enumerate(self.mid)}
        rows, cols, vals = [], [], []
        for j, r in enumerate(m['reactions']):
            d = r['metabolites']
            d = ast.literal_eval(d) if isinstance(d, str) else d
            for met, v in d.items():
                rows.append(mi[met]); cols.append(j); vals.append(float(v))
        self.S = sparse.csc_matrix((vals, (rows, cols)), shape=(len(self.mid), len(self.rid)))
        self.lb = np.array([float(r['lower_bound']) for r in m['reactions']])
        self.ub = np.array([float(r['upper_bound']) for r in m['reactions']])
        self.rule = [r.get('gene_reaction_rule', '') or '' for r in m['reactions']]
        self.genes = [g['id'] for g in m['genes'] if g['id'] != '0']
        self.subsystem = [r.get('subsystem', '') for r in m['reactions']]
        self.name = [r.get('name', '') for r in m['reactions']]
        self.by_gene = {}
        for j, s in enumerate(self.rule):
            for g in set(re.findall(r'[0-9]+_AT[0-9]+', s)):
                self.by_gene.setdefault(g, []).append(j)
        self.b = np.zeros(len(self.mid))
        # A reaction that touches one substance only is a way in or out of the whole model: an exchange (EX_), a
        # sink (SK_) or a demand (DM_). Every one of them can feed the cell for free unless it is shut.
        self.boundary = [j for j in range(len(self.rid)) if self.S.indptr[j + 1] - self.S.indptr[j] == 1]

    # -------------------------------------------------- the medium
    def set_medium(self, medium, uptake=UPTAKE, carbon=CARBON, carbon_rate=CARBON_RATE):
        """Shut every way in, then open the medium's substances. Anything may still be let out."""
        for j in self.boundary:
            self.lb[j] = 0.0
            self.ub[j] = max(self.ub[j], BIG)
        missing = []
        for r in medium:
            j = self.index.get(r)
            if j is None:
                missing.append(r); continue
            self.lb[j] = -(carbon_rate if r == carbon else uptake)
        return missing

    # -------------------------------------------------- solving
    def grow(self, off=(), objective=BIOMASS):
        """The fastest the cell can make new cell, with the reactions in `off` shut. None if it cannot balance."""
        lb, ub = self.lb.copy(), self.ub.copy()
        for j in off:
            lb[j] = 0.0; ub[j] = 0.0
        c = np.zeros(len(self.rid)); c[self.index[objective]] = -1.0
        r = linprog(c, A_eq=self.S, b_eq=self.b, bounds=np.c_[lb, ub], method='highs')
        return float(-r.fun) if r.success else None


# ---------------------------------------------------------------- gene rules
def parse_rule(s):
    """A reaction's gene rule as a little tree: ('and'|'or', parts) or ('gene', id). Empty rule -> None."""
    s = (s or '').strip()
    if not s:
        return None
    toks = re.findall(r'\(|\)|[0-9]+_AT[0-9]+|and|or|AND|OR', s)
    if not any(re.fullmatch(r'[0-9]+_AT[0-9]+', t) for t in toks):
        return None                   # one rule in Recon3D is the placeholder "0": no known gene
    pos = [0]

    def expr():                       # or binds loosest
        parts = [term()]
        while pos[0] < len(toks) and toks[pos[0]].lower() == 'or':
            pos[0] += 1; parts.append(term())
        return parts[0] if len(parts) == 1 else ('or', parts)

    def term():
        parts = [atom()]
        while pos[0] < len(toks) and toks[pos[0]].lower() == 'and':
            pos[0] += 1; parts.append(atom())
        return parts[0] if len(parts) == 1 else ('and', parts)

    def atom():
        if pos[0] >= len(toks):
            return ('gene', '0')      # a rule that runs out: treat the missing part as a gene nobody deletes
        t = toks[pos[0]]; pos[0] += 1
        if t == '(':
            e = expr()
            if pos[0] < len(toks) and toks[pos[0]] == ')':
                pos[0] += 1
            return e
        return ('gene', t)

    return expr()


def rule_true(node, dead):
    """Can the reaction still run when the genes in `dead` are gone?"""
    if node is None:
        return True
    k = node[0]
    if k == 'gene':
        return node[1] not in dead
    if k == 'and':
        return all(rule_true(p, dead) for p in node[1])
    return any(rule_true(p, dead) for p in node[1])


def shut_by(model, trees, dead):
    """Which reactions stop when those genes are gone (only reactions that have a rule)."""
    hit = set()
    for g in dead:
        for j in model.by_gene.get(g, ()):
            if not rule_true(trees[j], dead):
                hit.add(j)
    return sorted(hit)


# ---------------------------------------------------------------- the outside data
def entrez(gene_id):
    """Recon3D names a gene 1591_AT1: the Entrez number and a transcript. Keep the number."""
    return gene_id.split('_')[0]


def read_orcs_index(path):
    return list(csv.DictReader(open(path, errors='ignore'), delimiter='\t'))


def read_screen(path):
    """One CRISPR screen: Entrez id -> (symbol, was it a hit)."""
    out = {}
    with open(path, errors='ignore') as f:
        rd = csv.DictReader(f, delimiter='\t')
        for row in rd:
            gid = (row.get('IDENTIFIER_ID') or '').strip()
            if row.get('IDENTIFIER_TYPE') != 'ENTREZ_GENE' or not gid.isdigit():
                continue
            out[gid] = ((row.get('OFFICIAL_SYMBOL') or '').strip(), (row.get('HIT') or '').strip().upper() == 'YES')
    return out


def read_fpkm(path):
    """The HeLa column of the expression table: gene symbol -> its middle reading."""
    out = {}
    with open(path, errors='ignore') as f:
        f.readline()
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 3 or not p[1]:
                continue
            v = p[2].split(',')
            try:
                out[p[1]] = float(v[len(v) // 2])
            except ValueError:
                pass
    return out
