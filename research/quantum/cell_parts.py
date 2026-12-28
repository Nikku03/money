"""The parts of the published whole-cell model of the minimal cell JCVI-syn3A, read by our own code
(quantum machine thread, experiment 58, not trading). Used by cell_life.py and cell_time_run.py.

The model is Thornburg et al., Cell 185:345 (2022), doi 10.1016/j.cell.2021.12.025; its files are the authors'
archive at Zenodo, doi 10.5281/zenodo.5780120 (the folder CME_ODE). Nothing here is new to science.

What this file does: reads the authors' data tables (rate constants, starting amounts, the reaction list, protein
counts) and builds the 175 rate equations of the cell's chemistry as arrays of numbers. Part of the model exists only
inside the authors' Python programs (defMetRxns.py, lipid_patch.py, PPP_patch.py). Those programs are never run and
never imported: their text is parsed with Python's ast module, which builds a tree and executes nothing, and the
numbers and names are read off the tree. A rate law written out as text is turned into arithmetic by walking its tree
with a short list of allowed operations (numbers, names, + - * / **), never with eval or exec. Parsing the authors'
text makes Python print a few SyntaxWarnings about their strings; they are harmless and are left to print.
"""
import re, ast, csv, math, numpy as np, xml.etree.ElementTree as ET
NA = 6.022e23
def vol_of_sa(sa_nm2):
    r = math.sqrt(sa_nm2 / 4 / math.pi) * 1e-9; return min((4 / 3) * math.pi * r ** 3 * 1000, 6.70e-17)
V0 = (4 / 3) * math.pi * (200e-9) ** 3 * 1000

def sbtab(path):
    """The tables of an SBtab file: name -> list of rows (dicts keyed by the column names without '!')."""
    out = {}; name = None; hdr = None
    for line in open(path, encoding='utf-8', errors='replace').read().split('\n'):
        if line.startswith('!!'):
            m = re.search(r"TableName='([^']+)'", line); name = m.group(1) if m else None; hdr = None
            if name: out[name] = []
            continue
        if name is None or not line.strip(): continue
        cells = line.rstrip('\r').split('\t')
        if hdr is None:
            if cells[0].startswith('!'): hdr = [c.lstrip('!') for c in cells]
            continue
        if cells[0].startswith('%'): continue
        out[name].append(dict(zip(hdr, cells)))
    return out

def sbml_rx(path):
    """name -> (reactants [(species, n)], products [(species, n)]) from an SBML file."""
    root = ET.parse(path).getroot(); ns = {'s': root.tag.split('}')[0][1:]}; out = {}
    for r in root.find('s:model', ns).find('s:listOfReactions', ns):
        def side(tag):
            L = r.find(tag, ns); return [] if L is None else [(x.get('species'), float(x.get('stoichiometry', 1))) for x in L]
        out[r.get('name')] = (side('s:listOfReactants'), side('s:listOfProducts'))
    return out

def xlsx(path, sheet, skip=0):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]; return [r for r in ws.iter_rows(values_only=True)][skip:]

class Data:
    def __init__(s, D):
        s.D = D; s.cent = sbtab(D + 'Central_AA_Zane_Balanced_direction_fixed_nounqATP.tsv'); s.nuc = sbtab(D + 'Nucleotide_Kinetic_Parameters.tsv')
        s.lip = sbtab(D + 'lipid_NoH2O_balanced_model.tsv'); s.trans = sbtab(D + 'transport_NoH2O_Zane-TB-DB.tsv'); s.rx = sbml_rx(D + 'iMB155_NoH2O.xml')
        s.const = {r['FormKey']: float(r['parVal']) for r in csv.DictReader(open(D + 'GlobalParameters_Zane-TB-DB.csv', encoding='utf-8', errors='replace'))}
        rec = xlsx(D + 'reconstruction.xlsx', 'Reactions'); s.gpr = {r[2]: (None if r[6] is None else str(r[6])) for r in rec[1:] if r[2]}
        ann = xlsx(D + 'FBA/Syn3A_annotation_compilation.xlsx', 'Syn3A_annotation_compilation_condensed'); s.mm2j2 = {str(r[5]).strip(): str(r[13]).strip() for r in ann[1:] if r[5] and r[13]}
        gb2 = open(D + 'syn2.gb').read(); s.j2aoe = {}
        for blk in re.split(r'\n     CDS  ', gb2)[1:]:
            a = re.search(r'/locus_tag="([^"]+)"', blk); b = re.search(r'/protein_id="([^"]+)"', blk.split('\n     gene  ')[0])
            if a and b: s.j2aoe[a.group(1)] = b.group(1)
        prot = xlsx(D + 'proteomics.xlsx', 'Proteomics', skip=2); s.aoe = {r[0]: float(r[21]) for r in prot if r[0] and r[21] is not None}
        s.man = dict(l.strip().split(',') for l in open(D + 'manual_GPR_conversion.csv') if ',' in l)
    def ptn_count(s, mm):
        """Starting copies of the protein of gene MMSYN1_xxxx: the proteomics figure, at least 10."""
        try: aoe = s.man[mm] if mm in s.man else s.j2aoe[s.mm2j2[mm]]; return max(10, round(s.aoe[aoe]))
        except KeyError: return 10
    def init_conc(s, met):
        for T in (s.cent, s.nuc, s.lip, s.trans):
            for r in T['Compound']:
                if r['Compound'] == met: return float(r['InitialConcentration'])
        return None

CENT = ["PGI","PFK","FBA","TPI","GAPD","PGK","PGM","ENO","PYK","LDH_L","PDH_acald","PDH_E3","PTAr","ACKr","NOX","TALA","TKT1","TKT2","RPE","RPI","PRPPS","PPM","PPM2","DRPA","GAPDP"]
COF = ["NCTPPRT","NNATr","NADS","NADK","RBFK","FMNAT","5FTHFPGS","FTHFCL","MTHFC","GHMT","MTHFD"]
LIP = ['GLYK','ACPS','BPNT','FAKr','ACPPAT','APG3PAT','AGPAT','DASYN','PGSA','PGPP','CLPNS','PGMT','PAPA','GALU','UDPG4E','UDPGALM','DAGGALT']
PYK = {'R_PYK2': .11, 'R_PYK3': .21, 'R_PYK4': .17, 'R_PYK5': .18, 'R_PYK6': .26, 'R_PYK7': .13, 'R_PYK8': .05, 'R_PYK9': .01}; PGK = {'R_PGK2': .17, 'R_PGK3': .64, 'R_PGK4': .16}

def safe_num(expr, env):
    """A number from an arithmetic expression in a text file, without running it: numbers, known names, + - * / **, min."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
        if isinstance(n, ast.Name): return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return a / b
            if isinstance(n.op, ast.Pow): return a ** b
        raise ValueError('not plain arithmetic: ' + ast.dump(n)[:80])
    return ev(ast.parse(expr.strip(), mode='eval').body)

def generic(d):
    """The reactions that follow the one general rate law, built from the tables (our reading of the authors' loop)."""
    nucl = [l.strip() for l in open(d.D + 'nucleo_rxns_list.txt') if l.strip()]; nucl = [x for x in nucl if x not in ('NTD9', 'DCDPMP', 'DCTPMP', 'DCTPDP', 'CTPDP', 'PYK', 'PGK')]
    out = []
    for names, T in ((CENT, d.cent), (['FMETTRS'], d.cent), (nucl, d.nuc), (LIP, d.lip), (COF, d.cent)):
        par = {}
        for r in T['Parameter']: par.setdefault(r['Reaction:SBML:reaction:id'], []).append(r['Mode'])
        km = {r['Quantity']: float(r['Value']) for r in T['Quantity']}
        for name in names:
            rid = 'R_' + name; subs, prods = d.rx[name]; R = dict(id=name, kind='enz', S=[], P=[], st={}, kF=float(par[rid][3]), kR=float(par[rid][4]), gpr=d.gpr.get(name))
            if rid in PYK: R['kF'] = 3204 * PYK[rid]
            if rid in PGK: R['kF'] = 220 * PGK[rid]
            for side, lst, sign in (('S', subs, -1), ('P', prods, 1)):
                for sp, n in lst:
                    k = km['kmc_' + rid + '_' + sp + '_' + rid]
                    for _ in range(int(abs(n))): R[side].append((sp, k))
                    if sp not in d.const: R['st'][sp] = sign * abs(n)
            out.append(R)
    return out

# ---------------------------------------------------------------------------------------------------------------
# The special reactions are written in the authors' program as lines of the form model.addReaction(...),
# model.addParameter(...). We do not run that program: its text is parsed (Python's ast, which builds a tree
# and executes nothing) and the calls are read off the tree as data.
def _gene(node):
    """pmap['M_PTN_JCVISYN3A_0010_c'] -> 'M_PTN_JCVISYN3A_0010_c'"""
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'pmap': return node.slice.value
    return None
class TextReader:
    def __init__(s): s.num = {}; s.txt = {}; s.enz = {}; s.law = {}; s.forms = {}; s.rx = {}; s.order = []; s.last = None; s.mets = set(); s.tables = {}
    def enzyme(s, node):
        """An enzyme level as ('sum', [('min', [species...]), ...]) from Rxns.partTomM(...) expressions; None if it is not one."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = s.enzyme(node.left), s.enzyme(node.right); return None if a is None or b is None else ('sum', a[1] + b[1])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'partTomM':
            x = node.args[0]
            if _gene(x): return ('sum', [('min', [_gene(x)])])
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == 'min': return ('sum', [('min', [_gene(a) for a in x.args])])
        if isinstance(node, ast.Name) and node.id in s.enz: return s.enz[node.id]
        return None
    def value(s, node):
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.Name):
            for tab in (s.num, s.txt, s.enz, s.law):
                if node.id in tab: return tab[node.id]
            raise KeyError(node.id)
        e = s.enzyme(node)
        if e is not None: return e
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'Enzymatic': return ('enz', int(node.args[0].value), int(node.args[1].value))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'RateForm': return s.value(node.args[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in s.law_funcs: return s.law_funcs[node.func.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and isinstance(s.value(node.left), str): return s.value(node.left) + s.value(node.right)
        return safe_num(ast.unparse(node), s.num)
    def rid(s, node):
        if isinstance(node, ast.Name) and node.id == 'rxnIndx': return s.last
        return s.value(node)
    def call(s, c):
        f = c.func.attr; kw = {k.arg: k.value for k in c.keywords}; a = list(c.args)
        if f == 'addRateForm': s.forms[s.value(a[0])] = s.value(a[1])
        elif f == 'addReaction':
            rid = s.value(a[0]); s.rx[rid] = dict(id=rid, form=s.value(a[1]), par={}, sub={}, prod={}, st={}); s.order.append(rid); s.last = rid
        elif f == 'addParameter':
            rid = s.rid(a[0]); key = s.value(a[1] if len(a) > 1 else kw['rxnFormKey']); val = s.value(a[2] if len(a) > 2 else kw['value'])
            s.rx.setdefault(rid, dict(id=rid, form=None, par={}, sub={}, prod={}, st={}, patch=True))['par'][key] = val
        elif f in ('addSubstrate', 'addProduct'):
            rid = s.rid(a[0]); key = s.value(a[1]); m = s.value(a[2]); s.rx[rid]['sub' if f == 'addSubstrate' else 'prod'][key] = m
            st = s.value(a[3]) if len(a) > 3 else (s.value(kw['stoich']) if 'stoich' in kw else 0)
            if st: s.rx[rid]['st'][m] = st
        elif f == 'addMetabolite': s.mets.add(s.value(a[0]))
    def run(s, body, law_funcs=None):
        s.law_funcs = law_funcs or {}
        for st in body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                t = st.targets[0]
                if isinstance(t, ast.Attribute) and isinstance(st.value, ast.Call) and getattr(st.value.func, 'attr', '') == 'RateForm': s.forms[t.attr] = s.value(st.value); continue
                if not isinstance(t, ast.Name): continue
                v = st.value
                if isinstance(v, ast.Call) and getattr(v.func, 'attr', '') == 'addReaction': s.call(v); continue
                if isinstance(v, ast.List): s.tables[t.id] = v; continue
                try: val = s.value(v)
                except (KeyError, ValueError, AttributeError, IndexError): continue
                if isinstance(val, str): s.txt[t.id] = val
                elif isinstance(val, tuple) and val and val[0] == 'sum': s.enz[t.id] = val
                elif isinstance(val, tuple): s.law[t.id] = val
                elif isinstance(val, (int, float)): s.num[t.id] = float(val)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute) and st.value.func.attr.startswith('add'): s.call(st.value)

def special(P):
    """The special reactions and the later corrections, read from the text of defMetRxns.py, lipid_patch.py and PPP_patch.py."""
    T = TextReader()
    tree = ast.parse(open(P + 'defMetRxns.py').read()); fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'addReactionsToModel'][0]
    start = [i for i, st in enumerate(fn.body) if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Attribute) and st.targets[0].attr == 'explicitTwoSubTwoProd'][0]
    body = fn.body[start:]; loop = [st for st in body if isinstance(st, ast.For)]; assert len(loop) == 1
    T.run([st for st in body if not isinstance(st, ast.For)])
    # the amino acid transport table: one symporter and one ABC importer per amino acid (our own code for the loop's body)
    rows = [[T.value(c) for c in row.elts] for row in T.tables['aaTransport'].elts]; symp, glu, abc = T.enz['enzConc_AaTransSymp'], T.enz['enzConc_GluTrans'], T.enz['enzConc_AaTransAbc']
    for rs, ra, m, km, ks, ka, ext in rows:
        T.rx[rs] = dict(id=rs, form=('enz', 1, 1), par={'Enzyme': glu if 'glu' in m else symp, 'kcatF': ks, 'kcatR': 0, 'Sub1': ext, 'KmSub1': km, 'KmProd1': km}, sub={}, prod={'Prod1': m}, st={}); T.order.append(rs)
        T.rx[ra] = dict(id=ra, form=('enz', 1, 1), par={'Enzyme': abc, 'kcatF': ka, 'kcatR': 0, 'Sub1': ext, 'KmSub1': km, 'KmProd1': km, 'KmSub2': 2.8, 'KmProd2': 2.8, 'KmProd3': 10}, sub={'Sub2': 'M_atp_c'}, prod={'Prod1': m, 'Prod2': 'M_adp_c', 'Prod3': 'M_pi_c'}, st={}); T.order.append(ra)
    for fname, funcs in (('lipid_patch.py', ('addLipidParams', 'addTransportParams')), ('PPP_patch.py', ('addPppParams',))):
        tree = ast.parse(open(P + fname).read()); defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}; laws = {}
        for n in defs.values():   # a function that only returns a rate-form string
            ret = [x for x in n.body if isinstance(x, ast.Assign) and getattr(x.targets[0], 'id', '') == 'rateform']
            if ret and isinstance(ret[0].value, ast.Constant): laws[n.name] = ret[0].value.value
        T.run([x for x in tree.body if isinstance(x, ast.Assign)])   # the file's own constants
        for f in funcs: T.run(defs[f].body, laws)
    for r in T.rx.values():
        if isinstance(r.get('form'), str) and r['form'] in T.forms: r['form'] = T.forms[r['form']]
    return T

# ---------------------------------------------------------------------------------------------------------------
def compile_expr(text, lookup):
    """A rate law written as text -> a function of the concentration vector, built by walking its syntax tree
    (numbers, names, + - * / **). Nothing in the text is executed. lookup(name) gives ('c', index) or ('k', number)
    or ('p', slot) for a value that changes with the cell (an enzyme level)."""
    def ev(n):
        if isinstance(n, ast.Constant): v = float(n.value); return lambda c, p: v
        if isinstance(n, ast.Name):
            kind, x = lookup(n.id)
            if kind == 'c': return lambda c, p: c[x]
            if kind == 'p': return lambda c, p: p[x]
            return lambda c, p: x
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): a = ev(n.operand); return lambda c, p: -a(c, p)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return lambda c, p: a(c, p) + b(c, p)
            if isinstance(n.op, ast.Sub): return lambda c, p: a(c, p) - b(c, p)
            if isinstance(n.op, ast.Mult): return lambda c, p: a(c, p) * b(c, p)
            if isinstance(n.op, ast.Div): return lambda c, p: a(c, p) / b(c, p)
            if isinstance(n.op, ast.Pow): return lambda c, p: a(c, p) ** b(c, p)
        raise ValueError('not plain arithmetic: ' + ast.dump(n)[:80])
    return ev(ast.parse(text.strip(), mode='eval').body)

TRANSPORT = ['GLCpts0', 'GLCpts1', 'GLCpts2', 'GLCpts3', 'GLCpts4', 'ACt', 'PYRt2r', 'L_LACt2r', 'GLYCt', 'FAt', 'CHOLt']
LIPMETS = ["udpg_c","udpgal_c","ap_c","pa_c","glyc_c","glyc3p_c","coa_c","pap_c","1ag3p_c","cdpdag_c","pg3p_c","pg_c","clpn_c","12dgr_c","galfur12dgr_c","udpgalfur_c","fa_c"]
NUCMETS = ["cytd_c","cmp_c","cdp_c","ctp_c","dcyt_c","dcmp_c","dcdp_c","dctp_c","gsn_c","gua_c","gmp_c","gdp_c","gtp_c","dgsn_c","dgmp_c","dgdp_c","dgtp_c","ura_c","uri_c","ump_c","udp_c","utp_c","duri_c","dump_c","dudp_c","dutp_c",
           "adn_c","ade_c","dad_2_c","damp_c","dadp_c","datp_c","thymd_c","dtmp_c","dtdp_c","dttp_c","glu__L_c","gln__L_c","ppi_c"]
EXTRA0 = {"M_tag_c": 1.95, "M_pc_c": 1.20, "M_sm_c": 9.22, "M_chsterol_c": 23.29, "M_k_c": 10, "M_ca2_c": 1.41, "M_mg2_c": 2.36}

class Metab:
    """The cell's chemistry as one set of rate equations."""
    def __init__(s, d, T):
        s.d = d; rx = []
        def gpr_spec(g):
            if g is None or g == 'nan': return None
            genes = ['M_PTN_JCVISYN3A_' + x.split('SYN1_')[1] + '_c' for x in re.findall(r'\bMM[A-Z0-9_]{1,}\b', g)]
            if len(genes) == 1: return ('sum', [('min', genes)])
            return ('sum', [('min', [x]) for x in genes]) if ' or ' in g.lower() else ('sum', [('min', genes)])
        for R in generic(d):
            R['enz'] = gpr_spec(R.pop('gpr')); p = T.rx.get(R['id'])
            if p is not None and p.get('patch'):
                for k, v in p['par'].items():
                    if k == 'kcatF': R['kF'] = v
                    elif k == 'kcatR': R['kR'] = v
                    elif k.startswith('KmSub'): i = int(k[5:]) - 1; R['S'][i] = (R['S'][i][0], v)
                    elif k.startswith('KmProd'): i = int(k[6:]) - 1; R['P'][i] = (R['P'][i][0], v)
                    else: raise ValueError((R['id'], k))
            rx.append(R)
        q = {}
        for Tb in (d.cent, d.nuc, d.lip, d.trans):
            for r in Tb['Quantity']:
                if r['Quantity'] and len(r['Quantity']) > 1 and r['Quantity'] not in q: q[r['Quantity']] = float(r['Value'])
        for row in d.trans['Reaction']:
            if row['Name'] not in TRANSPORT: continue
            lhs, rhs = re.split(r'<=>|-->', row['ReactionFormula']); st = {}
            for side, sign in ((lhs, -1), (rhs, 1)):
                for sp in [x.strip() for x in side.split('+')]: st[sp] = st.get(sp, 0) + sign
            rx.append(dict(id=row['Name'], kind='expr', form=row['KineticLaw'], bind={}, st=st, q=q))
        for rid in T.order:
            r = T.rx[rid]; f = r['form']; st = {}
            for m in r['sub'].values(): st[m] = st.get(m, 0) - 1
            for m in r['prod'].values(): st[m] = st.get(m, 0) + 1
            st.update(r['st'])
            if isinstance(f, tuple):
                a, b = f[1], f[2]; g = lambda side, i: r[side].get(('Sub' if side == 'sub' else 'Prod') + str(i), r['par'].get(('Sub' if side == 'sub' else 'Prod') + str(i)))
                rx.append(dict(id=rid, kind='enz', S=[(g('sub', i), r['par']['KmSub%d' % i]) for i in range(1, a + 1)], P=[(g('prod', i), r['par']['KmProd%d' % i]) for i in range(1, b + 1)],
                               kF=r['par']['kcatF'], kR=r['par']['kcatR'], enz=r['par']['Enzyme'], st=st))
            else:
                bind = dict(r['par']); bind.update(r['sub']); bind.update(r['prod']); bind.setdefault('onoff', 1)
                rx.append(dict(id=rid, kind='expr', form=re.sub(r'\$(\w+)', r'\1', f), bind=bind, st=st, q={}))
        s.rx = rx; s.ids = [r['id'] for r in rx]
        # which names are substances that change, and which are held fixed
        def fixed(name):
            if name in d.const: return d.const[name]
            if name.endswith('_e'): return d.init_conc(name)
            return None
        names = []
        for r in rx:
            refs = list(r['st']) + ([x for x, _ in r['S'] + r['P'] if isinstance(x, str)] if r['kind'] == 'enz' else [v for v in r['bind'].values() if isinstance(v, str)])
            if r['kind'] == 'expr' and r['q']: refs += [n.id for n in ast.walk(ast.parse(r['form'].strip(), mode='eval')) if isinstance(n, ast.Name) and n.id not in r['q'] and n.id not in d.const]
            for x in refs:
                if x in ('M_h_c', 'M_h_e'): continue
                if fixed(x) is None and x not in names: names.append(x)
        s.names = names; s.ix = {m: i for i, m in enumerate(names)}; n = len(names); s.n = n
        consts = [0.0]; cmap = {}
        def ref(x):
            """index into the long vector [changing substances, fixed values]"""
            if isinstance(x, str) and x in s.ix: return s.ix[x]
            v = float(fixed(x)) if isinstance(x, str) else float(x)
            if v not in cmap: cmap[v] = n + len(consts); consts.append(v)
            return cmap[v]
        E = [r for r in rx if r['kind'] == 'enz']; X = [r for r in rx if r['kind'] == 'expr']; s.E, s.X = E, X
        ms = max(len(r['S']) for r in E); mp = max(len(r['P']) for r in E)
        s.sidx = np.full((len(E), ms), n, dtype=int); s.skm = np.ones((len(E), ms)); s.smask = np.zeros((len(E), ms), dtype=bool)
        s.pidx = np.full((len(E), mp), n, dtype=int); s.pkm = np.ones((len(E), mp)); s.pmask = np.zeros((len(E), mp), dtype=bool)
        for i, r in enumerate(E):
            for j, (x, km) in enumerate(r['S']): s.sidx[i, j] = ref(x); s.skm[i, j] = km; s.smask[i, j] = True
            for j, (x, km) in enumerate(r['P']): s.pidx[i, j] = ref(x); s.pkm[i, j] = km; s.pmask[i, j] = True
        s.kF = np.array([float(r['kF']) for r in E]); s.kR = np.array([float(r['kR']) for r in E]); s.espec = [r['enz'] for r in E]
        s.xf = []; s.xspec = []; s.xdep = []
        for r in X:
            slots = []
            def lookup(name, r=r, slots=slots):
                if name in r['bind']:
                    v = r['bind'][name]
                    if isinstance(v, tuple): slots.append(v); return ('p', len(slots) - 1)
                    return ('c', ref(v)) if isinstance(v, str) else ('k', float(v))
                if name in r['q']: return ('k', r['q'][name])
                if name in ('M_h_c', 'M_h_e'): return ('k', 0.1)
                return ('c', ref(name))
            s.xf.append(compile_expr(r['form'], lookup)); s.xspec.append(slots)
            s.xdep.append(sorted({ref(x) for x in {v for v in r['bind'].values() if isinstance(v, str)} | set(r['st']) | {nd.id for nd in ast.walk(ast.parse(r['form'].strip(), mode='eval')) if isinstance(nd, ast.Name)} if isinstance(x, str) and x in s.ix}))
        s.consts = np.array(consts); s.order = [r['id'] for r in E] + [r['id'] for r in X]
        s.N = np.zeros((n, len(rx)))
        for j, r in enumerate(E + X):
            for m, v in r['st'].items():
                if m in s.ix: s.N[s.ix[m], j] += v
        s.nE = len(E); s.ev = np.zeros(len(E)); s.xp = [np.zeros(len(sl)) for sl in s.xspec]
    def enzymes(s, prot, V):
        """Enzyme concentrations (mM) from protein copies in a cell of volume V litres."""
        f = 1000.0 / (NA * V)
        def level(spec): return 0.001 if spec is None else f * sum(min(prot[g] for g in grp[1]) for grp in spec[1])
        s.ev = np.array([level(sp) for sp in s.espec]); s.xp = [np.array([level(sp) for sp in sl]) for sl in s.xspec]
    def rates(s, c):
        cc = np.concatenate([c, s.consts])
        a = np.where(s.smask, cc[s.sidx] / s.skm, 0.0); b = np.where(s.pmask, cc[s.pidx] / s.pkm, 0.0)
        num = s.kF * np.where(s.smask, a, 1.0).prod(1) - s.kR * np.where(s.pmask, b, 1.0).prod(1); den = (1 + a).prod(1) + (1 + b).prod(1) - 1
        v = np.empty(len(s.rx)); v[:s.nE] = s.ev * num / den
        for i, f in enumerate(s.xf): v[s.nE + i] = f(cc, s.xp[i])
        return v
    def rhs(s, t, c): return s.N @ s.rates(c)
    def drates(s, c):
        """d(rate)/d(concentration) for every reaction and changing substance, worked out by hand for the general law
        and by a small step for the few written-out laws."""
        n = s.n; cc = np.concatenate([c, s.consts]); J = np.zeros((len(s.rx), n + len(s.consts)))
        a = np.where(s.smask, cc[s.sidx] / s.skm, 0.0); b = np.where(s.pmask, cc[s.pidx] / s.pkm, 0.0)
        A = np.where(s.smask, a, 1.0); Bm = np.where(s.pmask, b, 1.0); A1 = 1 + a; B1 = 1 + b
        num = s.kF * A.prod(1) - s.kR * Bm.prod(1); den = A1.prod(1) + B1.prod(1) - 1; rows = np.arange(s.nE)
        for i in range(s.sidx.shape[1]):
            oth = np.delete(A, i, 1).prod(1); oth1 = np.delete(A1, i, 1).prod(1)
            np.add.at(J, (rows, s.sidx[:, i]), np.where(s.smask[:, i], s.ev * (s.kF * oth * den - num * oth1) / den ** 2 / s.skm[:, i], 0.0))
        for i in range(s.pidx.shape[1]):
            oth = np.delete(Bm, i, 1).prod(1); oth1 = np.delete(B1, i, 1).prod(1)
            np.add.at(J, (rows, s.pidx[:, i]), np.where(s.pmask[:, i], s.ev * (-s.kR * oth * den - num * oth1) / den ** 2 / s.pkm[:, i], 0.0))
        for i, f in enumerate(s.xf):
            for j in s.xdep[i]:
                h = 1e-6 * max(abs(cc[j]), 1e-3); keep = cc[j]; cc[j] = keep + h; up = f(cc, s.xp[i]); cc[j] = keep - h; dn = f(cc, s.xp[i]); cc[j] = keep; J[s.nE + i, j] = (up - dn) / (2 * h)
        return J[:, :n]
    def start(s, V=V0):
        """Starting concentrations (mM) of the changing substances, from the tables as the authors' setICs.py lists them."""
        d = s.d; c = np.zeros(s.n); miss = []
        def tab(T, m):
            for r in T['Compound']:
                if r['Compound'] == m: return float(r['InitialConcentration'])
        for m, i in s.ix.items():
            if m in EXTRA0: c[i] = EXTRA0[m]; continue
            v = tab(d.lip, m) if m[2:] in LIPMETS else (tab(d.nuc, m) if m[2:] in NUCMETS else tab(d.cent, m))
            if v is None: v = d.init_conc(m); miss.append(m)
            c[i] = 0.0 if v is None else v
        return c, miss

def named_proteins(d):
    """Proteins that the chemistry treats as substances with several forms (carrier proteins, the sugar-transport chain):
    species -> (gene MMSYN1_xxxx, made new?, share of the protein's copies at the start)."""
    out = {}
    for fn in ('protein_metabolites_frac.csv', 'membrane_protein_metabolites.csv'):
        for r in csv.DictReader(open(d.D + fn)):
            if not r['species'].startswith('M_PTN_'): out[r['species']] = (r['gene'], int(r['transcribe']), float(r['proteomics_fraction']))
    return out
