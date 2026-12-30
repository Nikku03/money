"""Pieces for experiment 62: one HeLa cell dying, step by step.

Experiment 61 asked a balance-sheet question: given the chemistry, what is the end state? It has no time in it at
all. This is the other kind: an initial event happens, and the cell is followed step by step to where it ends up.

The system is a published, curated model of what happens when a death signal (CD95 ligand) reaches a HeLa cell:
the receptor gathers a platform, caspase-8 is cut in stages (p55 to p43 to p18), it cuts Bid, and it cuts the two
marker proteins the biologists watched under the microscope. Kallenberger and others, Science Signaling 7, ra23
(2014); BioModels BIOMD0000000525, 18 substances and 19 steps.

Three ways to run the same steps are written here, all our own code:
 - smooth: the published way, amounts as continuous numbers, moved forward by our own small time steps;
 - a standard solver, as a check on our stepper;
 - molecule by molecule: one reaction event at a time, drawn at random with a chance set by how many molecules
   are about (the Gillespie way, the same as the minimal cell of experiment 58).

The model file is read by our own reader: the authors' and the curators' programs are read as text only, never
run. Nothing here is new to science.
"""

import hashlib, math, re
import numpy as np
import xml.etree.ElementTree as ET

NS = {'s': 'http://www.sbml.org/sbml/level2/version4', 'm': 'http://www.w3.org/1998/Math/MathML'}
AVOGADRO = 6.02214076e23


def exported(path, species):
    """The curators' own export of the same model as equations (a text file): who changes in which step.
    Read as text only. Their tool cuts every name to nine letters: reaction_ is step 1, reactio_1 step 2,
    reacti_10 step 11."""
    out = {}
    for line in open(path, errors='ignore'):
        m = re.match(r'd(\w+)/dt=(.*)', line.strip())
        if not m:
            continue
        tok = m.group(1)
        who = [x for x in species if x == tok] or [x for x in species if x[:9] == tok]
        if len(who) != 1:
            continue
        for c, r in re.findall(r'\(\s*(-?[0-9.]+)\s*\*\s*(reac\w*)\)', m.group(2)):
            tail = r.split('_')[-1]
            out[(who[0], 1 if tail == '' else int(tail) + 1)] = float(c)
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- reading the model
def _math(node):
    """MathML to a little tree: a number, a name, or (operator, parts)."""
    tag = node.tag.split('}')[-1]
    if tag == 'cn':
        return float((node.text or '0').strip())
    if tag == 'ci':
        return ('name', (node.text or '').strip())
    if tag == 'apply':
        kids = list(node)
        op = kids[0].tag.split('}')[-1]
        return (op, [_math(k) for k in kids[1:]])
    if tag == 'math':
        return _math(list(node)[0])
    raise ValueError('MathML part not handled: ' + tag)


def value(tree, env):
    """Work out a tree's value, with `env` giving every name."""
    if isinstance(tree, float):
        return tree
    op, part = tree
    if op == 'name':
        return env[part]
    v = [value(p, env) for p in part]
    if op == 'times':
        out = 1.0
        for x in v:
            out *= x
        return out
    if op == 'plus':
        return sum(v)
    if op == 'minus':
        return -v[0] if len(v) == 1 else v[0] - v[1]
    if op == 'divide':
        return v[0] / v[1]
    if op == 'power':
        return v[0] ** v[1]
    if op == 'root':
        return math.sqrt(v[0])
    raise ValueError('operator not handled: ' + op)


def names_in(tree, out=None):
    out = set() if out is None else out
    if isinstance(tree, float):
        return out
    if tree[0] == 'name':
        out.add(tree[1])
        return out
    for p in tree[1]:
        names_in(p, out)
    return out


class Steps:
    """A model as a list of steps: who turns into whom, and how fast each step goes."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        model = root.find('s:model', NS)
        self.name = model.get('name', '')
        self.comp = {c.get('id'): float(c.get('size', 1.0))
                     for c in model.find('s:listOfCompartments', NS)}
        self.param = {p.get('id'): float(p.get('value', 0.0))
                      for p in model.find('s:listOfParameters', NS)}
        sp = model.find('s:listOfSpecies', NS)
        self.species = [x.get('id') for x in sp]
        self.start = {x.get('id'): float(x.get('initialConcentration', x.get('initialAmount', 0.0))) for x in sp}
        self.rules = []
        rl = model.find('s:listOfRules', NS)
        if rl is not None:
            for r in rl:
                if r.tag.split('}')[-1] == 'assignmentRule':
                    self.rules.append((r.get('variable'), _math(r.find('m:math', NS))))
        self.rxn = []
        for r in model.find('s:listOfReactions', NS):
            def side(which):
                lst = r.find('s:listOf%s' % which, NS)
                return [] if lst is None else [(x.get('species'), float(x.get('stoichiometry', 1.0))) for x in lst]
            law = r.find('s:kineticLaw', NS)
            self.rxn.append(dict(id=r.get('id'), reactants=side('Reactants'), products=side('Products'),
                                 law=_math(law.find('m:math', NS))))
        # who changes by how much in each step
        idx = {s: i for i, s in enumerate(self.species)}
        self.S = np.zeros((len(self.species), len(self.rxn)))
        for j, r in enumerate(self.rxn):
            for s, n in r['reactants']:
                self.S[idx[s], j] -= n
            for s, n in r['products']:
                self.S[idx[s], j] += n
        # a species that no step changes stays put (here the receptor and the ligand)
        self.fixed = [s for i, s in enumerate(self.species) if not self.S[i].any()]
        self.idx = idx

    def env(self, y):
        e = dict(self.param); e.update(self.comp)
        for i, s in enumerate(self.species):
            e[s] = y[i]
        for var, tree in self.rules:
            e[var] = value(tree, e)
        return e

    def rates(self, y):
        """How fast each step runs right now (in the model's own units)."""
        e = self.env(np.maximum(y, 0.0))
        return np.array([value(r['law'], e) for r in self.rxn])

    def slope(self, y):
        return self.S @ self.rates(y)

    def y0(self):
        return np.array([self.start[s] for s in self.species])


# ---------------------------------------------------------------- the steps as plain sums of products
def _poly(tree, sym, const):
    """A rate law as a sum of products: {(indices of the amounts multiplied): number in front}."""
    if isinstance(tree, float):
        return {(): tree}
    op, part = tree
    if op == 'name':
        return {(sym[part],): 1.0} if part in sym else {(): const[part]}
    ps = [_poly(q, sym, const) for q in part]

    def mul(a, b):
        out = {}
        for ka, va in a.items():
            for kb, vb in b.items():
                k = tuple(sorted(ka + kb)); out[k] = out.get(k, 0.0) + va * vb
        return out

    def add(a, b, sign=1.0):
        out = dict(a)
        for k, v in b.items():
            out[k] = out.get(k, 0.0) + sign * v
        return out

    if op == 'times':
        out = ps[0]
        for q in ps[1:]:
            out = mul(out, q)
        return out
    if op == 'plus':
        out = ps[0]
        for q in ps[1:]:
            out = add(out, q)
        return out
    if op == 'minus':
        return {k: -v for k, v in ps[0].items()} if len(ps) == 1 else add(ps[0], ps[1], -1.0)
    if op == 'divide':
        if list(ps[1]) != [()]:
            raise ValueError('a rate law divides by something that changes: not handled')
        return {k: v / ps[1][()] for k, v in ps[0].items()}
    if op == 'power':
        if list(ps[1]) != [()] or ps[1][()] != int(ps[1][()]) or ps[1][()] < 0:
            raise ValueError('a rate law has a power that is not a whole number: not handled')
        out = {(): 1.0}
        for _ in range(int(ps[1][()])):
            out = mul(out, ps[0])
        return out
    raise ValueError('operator not handled: ' + op)


class Fast:
    """The same steps, laid out so that a rate is a few multiplications (no walking of trees).

    The state is every substance, then every quantity a rule sets (here the share of receptors a ligand has
    switched on). A rule's quantity is worked out once from the substances no step changes, and again whenever
    one of those is changed from outside (the ligand washed away, another dose).
    """

    def __init__(s, M):
        s.M = M
        s.names = list(M.species) + [v for v, _ in M.rules]
        s.n = len(s.names)
        sym = {nm: i for i, nm in enumerate(s.names)}
        const = dict(M.param); const.update(M.comp)
        for _, tree in M.rules:                 # a rule may only lean on substances that no step changes
            bad = [x for x in names_in(tree) if x in M.idx and x not in M.fixed]
            if bad:
                raise ValueError('a rule depends on a moving substance: not handled')
        mono, rows = [], []
        for j, r in enumerate(M.rxn):
            for k, c in _poly(r['law'], sym, const).items():
                if c != 0.0:
                    mono.append((k, c)); rows.append(j)
        s.deg = max(len(k) for k, _ in mono)
        s.idx = np.array([list(k) + [s.n] * (s.deg - len(k)) for k, _ in mono])      # index n is a fixed 1
        s.order = np.array([len(k) for k, _ in mono])
        s.coef = np.array([c for _, c in mono])
        s.G = np.zeros((len(M.rxn), len(mono)))
        for m, j in enumerate(rows):
            s.G[j, m] = 1.0
        s.S = np.vstack([M.S, np.zeros((len(M.rules), len(M.rxn)))])
        s.moving = np.array([nm not in M.fixed and nm in M.idx for nm in s.names])

    def start(s, over=None):
        """The starting state; `over` replaces some starting amounts (a dose, one cell's own amounts)."""
        st = dict(s.M.start); st.update(over or {})
        y = np.array([st[nm] for nm in s.M.species] + [0.0] * len(s.M.rules))
        return s.rules(y)

    def rules(s, y):
        y = np.array(y, float)
        e = dict(s.M.param); e.update(s.M.comp)
        for i, nm in enumerate(s.M.species):
            e[nm] = y[..., i]
        for k, (var, tree) in enumerate(s.M.rules):
            e[var] = value(tree, e); y[..., len(s.M.species) + k] = e[var]
        return y

    def rates(s, y, coef=None):
        ye = np.concatenate([y, np.ones(y.shape[:-1] + (1,))], axis=-1)
        return (ye[..., s.idx].prod(axis=-1) * (s.coef if coef is None else coef)) @ s.G.T

    def slope(s, y):
        return s.rates(np.maximum(y, 0.0)) @ s.S.T


# ---------------------------------------------------------------- the three ways to run it
def smooth(F, y0, t_end, dt, every=1, keep=None):
    """Our own stepper: fourth-order Runge-Kutta, a fixed small step. One cell or many at once (rows).
    `keep` is a list of columns to remember (all of them if left out)."""
    y = np.array(y0, float)
    n = int(round(t_end / dt))
    pick = (lambda v: v.copy()) if keep is None else (lambda v: v[..., keep].copy())
    ts, ys = [0.0], [pick(y)]
    for k in range(n):
        k1 = F.slope(y)
        k2 = F.slope(y + 0.5 * dt * k1)
        k3 = F.slope(y + 0.5 * dt * k2)
        k4 = F.slope(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % every == 0 or k == n - 1:
            ts.append((k + 1) * dt); ys.append(pick(y))
    return np.array(ts), np.array(ys)


def reference(F, y0, t_end, points=1201):
    """A standard solver, used only to check our own stepper."""
    from scipy.integrate import solve_ivp
    t = np.linspace(0, t_end, points)
    r = solve_ivp(lambda _, y: F.slope(y), (0, t_end), np.array(y0, float), t_eval=t, method='LSODA', rtol=1e-10, atol=1e-10)
    return r.t, r.y.T


def one_by_one(F, y0, t_end, scale, rng, grid, watch=()):
    """Molecule by molecule: one reaction event at a time, the next one and its moment drawn at random.

    `scale` is molecules per unit of the model's amounts. A step's chance per minute is its rate in the model's
    units times `scale`. `watch` is a list of (substance index, level in the model's units): the moment each
    first falls to its level is returned. Returns the amounts on `grid`, the watched moments, and how many times
    each step happened.
    """
    y = np.rint(np.array(y0, float) * scale)
    fixed = ~F.moving
    y[fixed] = np.array(y0, float)[fixed]             # the receptor, the ligand and the rule's share stay as given
    coef = F.coef * scale ** (1.0 - F.order)          # per-minute chances straight from molecule counts
    for m in range(len(F.coef)):                      # ...where a factor is a fixed quantity, it was never scaled
        coef[m] *= scale ** int(sum(1 for i in F.idx[m][:F.order[m]] if fixed[i]))
    St = F.S.T.copy()
    out = np.empty((len(grid), F.n)); g = 0
    seen = [None] * len(watch)
    lev = [(i, np.rint(l * scale)) for i, l in watch]
    count = np.zeros(St.shape[0], int)
    t = 0.0
    block = 4096; u = rng.random(2 * block); k = 0
    idx, G = F.idx, F.G.T
    one = np.ones(1)
    while True:
        a = (np.concatenate([y, one])[idx].prod(axis=1) * coef) @ G
        c = a.cumsum(); tot = c[-1]
        if tot <= 0.0:
            break
        if k >= 2 * block:
            u = rng.random(2 * block); k = 0
        t -= math.log(1.0 - u[k]) / tot
        while g < len(grid) and grid[g] <= t:
            out[g] = y; g += 1
        if t >= t_end:
            break
        j = int(c.searchsorted(u[k + 1] * tot)); k += 2
        if j >= len(c):
            j = len(c) - 1
        y += St[j]; count[j] += 1
        for w, (i, l) in enumerate(lev):
            if seen[w] is None and y[i] <= l:
                seen[w] = t
    while g < len(grid):
        out[g] = y; g += 1
    out[:, F.moving] /= scale
    return out, seen, count


# ---------------------------------------------------------------- reading the result
def half_time(ts, v, level):
    """When an amount first falls to `level` (straight line between the two readings around it). None if never."""
    below = np.nonzero(v <= level)[0]
    if not len(below):
        return None
    i = below[0]
    if i == 0:
        return float(ts[0])
    x0, x1, y0, y1 = ts[i - 1], ts[i], v[i - 1], v[i]
    return float(x0 + (y0 - level) * (x1 - x0) / (y0 - y1)) if y1 != y0 else float(x1)
