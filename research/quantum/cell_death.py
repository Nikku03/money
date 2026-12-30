"""Pieces for experiment 63: the film continued until the cell dies.

Experiment 62 followed a death signal in a HeLa cell step by step, and stopped where its model stops: at Bid, the
protein whose cut form carries the message to the mitochondria. The person: "ok, continue the film until the cell
actually dies, and how about new discoveries".

No single published model runs from the signal to the end for this signal in this cell. Two do, between them:
 - the receptor end: Kallenberger and others, Science Signaling 7, ra23 (2014), BioModels BIOMD0000000525 (HeLa
   made to carry extra receptor) and BIOMD0000000526 (ordinary HeLa). The signal CD95L, the platforms, caspase-8,
   the cutting of Bid. Fitted to films of single HeLa cells. Experiment 62.
 - the mitochondria and after: Albeck, Burke, Spencer, Lauffenburger and Sorger, PLoS Biology 6, e299 (2008),
   BioModels BIOMD0000000220 ("EARM 1.0"). Cut Bid wakes Bax, Bax gathers on the mitochondria and opens pores
   unless Bcl-2 holds it back, cytochrome c and Smac pour out, the apoptosome forms, caspase-3 is set free and
   cuts PARP and the rest of the cell. Fitted to films and blots of HeLa cells given another death signal (TRAIL).

This file joins them. THE JOIN, fixed here before the joined model was run for the first time:
 - The two models share one substance and nothing else: cut Bid. The first model makes it; the second uses it.
 - From the second model, every step that touches its own receptor end is left out: any substance that holds its
   ligand, its receptor, flip, caspase-8 in any form, BAR, or uncut Bid (by name: a part L, R, flip, pC8, C8, BAR
   or Bid). That drops 12 of its 42 steps: the receptor and caspase-8 steps the first model replaces, the direct
   cutting of caspase-3 by caspase-8, and the loop from caspase-6 back to caspase-8. The other 30 are kept as
   published, constants untouched.
 - The exchange rate, BY SHARE (the declared one): the second model's cell has 40,000 Bid molecules, the first
   model's has 236 units (224 in ordinary HeLa). One unit of the first is taken as 40,000 / 236 molecules of the
   second, so that the same share of the cell's Bid is cut in both. Reason: the second model's constants were
   fitted with its own count of Bid, so the share cut is the quantity its mitochondria understand.
 - The other exchange rate, BY COUNT, is run beside it and is not the declared one: one unit is 1,935 molecules
   (the first paper's 3 x 10^5 caspase-8 molecules for 155 units). It hands the second model 11 times more cut
   Bid than that model has Bid: the two papers disagree that much about how much Bid a HeLa cell holds.
 - Time is in minutes (the second model's constants are per second: times 60).

The readers are our own; the curators' exported equations are read as text, as a second transcription; nobody's
program is run. The smooth run uses a standard stiff solver (LSODA) because the second model has steps a thousand
times faster than others; our own small-step stepper is the check this time. Nothing here is new to science.
"""

import os, re, sys
import numpy as np
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_steps as cs

MATHML = 'http://www.w3.org/1998/Math/MathML'
DROP = ('L', 'R', 'flip', 'pC8', 'C8', 'BAR', 'Bid')      # the second model's own receptor end, by name part
REAL = 3.0e5 / 155.0                                     # molecules per unit, by count (experiment 62)


class Second:
    """Our reader for the second model: amounts in molecules, steps that may run both ways."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        ns = {'s': root.tag.split('}')[0][1:], 'm': MATHML}
        model = root.find('s:model', ns)
        self.name = model.get('name') or model.get('id', '')
        self.comp = {c.get('id'): float(c.get('size', 1.0)) for c in model.find('s:listOfCompartments', ns)}
        self.rules = []
        rl = model.find('s:listOfRules', ns)
        for r in ([] if rl is None else rl):
            if r.tag.split('}')[-1] != 'assignmentRule':
                raise ValueError('a rule that is not a plain assignment: not handled')
            self.rules.append((r.get('variable'), cs._math(r.find('m:math', ns))))
        ruled = {v for v, _ in self.rules}
        self.param = {p.get('id'): float(p.get('value')) for p in model.find('s:listOfParameters', ns)
                      if p.get('id') not in ruled}
        sp = list(model.find('s:listOfSpecies', ns))
        if any(x.get('initialAmount') is None for x in sp):
            raise ValueError('a substance not given as an amount: not handled')
        self.species = [x.get('id') for x in sp]
        self.label = {x.get('id'): x.get('name', x.get('id')) for x in sp}
        self.start = {x.get('id'): float(x.get('initialAmount')) for x in sp}
        self.rxn = []
        for r in model.find('s:listOfReactions', ns):
            change, who = {}, set()
            for which, sign in (('Reactants', -1.0), ('Products', 1.0), ('Modifiers', 0.0)):
                lst = r.find('s:listOf%s' % which, ns)
                for x in ([] if lst is None else lst):
                    who.add(x.get('species'))
                    if sign:
                        change[x.get('species')] = change.get(x.get('species'), 0.0) + sign * float(x.get('stoichiometry', 1.0))
            law = r.find('s:kineticLaw', ns)
            loc = law.find('s:listOfParameters', ns)
            if loc is not None and len(loc):
                raise ValueError('a rate law with constants of its own: not handled')
            self.rxn.append(dict(id=r.get('id'), change={k: v for k, v in change.items() if v}, who=who,
                                 law=cs._math(law.find('m:math', ns))))

    def dropped(self):
        """The substances of the receptor end, by the rule in this file's opening."""
        return [s for s in self.species if set(s.split('_')) & set(DROP)]

    def kept(self):
        gone = set(self.dropped())
        return [r for r in self.rxn if not (r['who'] & gone)]


def exported2(path, species):
    """The curators' export of the second model as equations (text): who changes by how much in which step."""
    out = {}
    for line in open(path, errors='ignore'):
        m = re.match(r'd(\w+)/dt=(.*)', line.strip())
        if not m:
            continue
        who = [x for x in species if x == m.group(1)] or [x for x in species if x[:9] == m.group(1)]
        if len(who) != 1:
            continue
        for c, r in re.findall(r'\(\s*(-?[0-9.]+)\s*\*\s*(re\d+)\)', m.group(2)):
            out[(who[0], r)] = out.get((who[0], r), 0.0) + float(c)
    return out


class Net:
    """Steps laid out for running: every step goes one way, and its rate is a sum of plain products."""

    def __init__(s, names, start, steps, fixed=(), fix=None):
        s.names = list(names); s.n = len(s.names)
        s.ix = {nm: i for i, nm in enumerate(s.names)}
        mono, rows = [], []
        for j, (label, change, terms) in enumerate(steps):
            for who, c in terms:
                if c <= 0:
                    raise ValueError('a step with a rate that is not positive')
                mono.append((tuple(s.ix[w] for w in who), c)); rows.append(j)
        s.labels = [st[0] for st in steps]
        s.deg = max(len(k) for k, _ in mono)
        s.idx = np.array([list(k) + [s.n] * (s.deg - len(k)) for k, _ in mono])
        s.order = np.array([len(k) for k, _ in mono])
        s.coef = np.array([c for _, c in mono])
        s.G = np.zeros((len(steps), len(mono)))
        for m, j in enumerate(rows):
            s.G[j, m] = 1.0
        s.S = np.zeros((s.n, len(steps)))
        for j, (_, change, _) in enumerate(steps):
            for nm, a in change.items():
                s.S[s.ix[nm], j] = a
        s.moving = np.array([nm not in fixed for nm in s.names])
        s.y0 = np.array([start[nm] for nm in s.names], float)
        s.fix = fix or (lambda y: y)
        s.y0 = s.fix(s.y0)

    def rates(s, y):
        ye = np.concatenate([y, np.ones(y.shape[:-1] + (1,))], axis=-1)
        return (ye[..., s.idx].prod(axis=-1) * s.coef) @ s.G.T

    def slope(s, y):
        return s.rates(np.maximum(y, 0.0)) @ s.S.T


def _terms(law, names, const):
    """A rate law as plain products of substances: the forward ones and the backward ones."""
    poly = cs._poly(law, {nm: nm for nm in names}, const)
    return [(k, c) for k, c in poly.items() if c > 0], [(k, -c) for k, c in poly.items() if c < 0]


def second_steps(E, rxn, units=1.0, per=1.0, rename=None):
    """Steps of the second model, one-way. `units` is molecules per unit and `per` seconds per unit of time."""
    rename = rename or {}
    const = dict(E.param); const.update(E.comp)
    nm = lambda x: rename.get(x, x)
    out = []
    for r in rxn:
        fwd, back = _terms(r['law'], E.species, const)
        conv = lambda terms: [(tuple(nm(w) for w in k), c * per * units ** (len(k) - 1)) for k, c in terms]
        ch = {nm(k): v for k, v in r['change'].items()}
        if fwd:
            out.append((r['id'], ch, conv(fwd)))
        if back:
            out.append((r['id'] + ' back', {k: -v for k, v in ch.items()}, conv(back)))
    return out


def alone(E):
    """The second model by itself, as published: molecules and seconds."""
    return Net(E.species, E.start, second_steps(E, E.rxn))


def joined(K, E, bridge='share'):
    """The two models joined at cut Bid. Amounts in the first model's units, time in minutes."""
    u = {'share': E.start['Bid'] / K.start['Bid'], 'count': REAL}[bridge]
    gone = set(E.dropped())
    extra = [s for s in E.species if s not in gone and s != 'tBid']
    rule = [v for v, _ in K.rules]
    names = list(K.species) + rule + extra
    if len(set(names)) != len(names):
        raise ValueError('the two models share a name other than cut Bid')
    const = dict(K.param); const.update(K.comp)
    steps = []
    for j, r in enumerate(K.rxn):
        fwd, back = _terms(r['law'], list(K.species) + rule, const)
        if back:
            raise ValueError('a step of the first model runs backwards')
        ch = {}
        for sp, st in r['reactants']:
            ch[sp] = ch.get(sp, 0.0) - st
        for sp, st in r['products']:
            ch[sp] = ch.get(sp, 0.0) + st
        steps.append(('first %d' % (j + 1), {k: v for k, v in ch.items() if v}, fwd))
    steps += second_steps(E, E.kept(), units=u, per=60.0)
    start = dict(K.start)
    start.update({v: 0.0 for v in rule})
    start.update({s: E.start[s] / u for s in extra})
    nK = len(K.species)

    def fix(y):
        y = np.array(y, float)
        e = dict(K.param); e.update(K.comp)
        for i, sp in enumerate(K.species):
            e[sp] = y[..., i]
        for k, (var, tree) in enumerate(K.rules):
            e[var] = cs.value(tree, e); y[..., nK + k] = e[var]
        return y

    net = Net(names, start, steps, fixed=set(K.fixed) | set(rule), fix=fix)
    net.units = u
    return net


def film(net, y0, t_end, step=0.25, rtol=1e-8, atol=1e-8):
    """The smooth run with a standard stiff solver; readings every `step`."""
    from scipy.integrate import solve_ivp
    t = np.arange(0.0, t_end + step / 2, step)
    r = solve_ivp(lambda _, y: net.slope(y), (0.0, t[-1]), np.array(y0, float), t_eval=t, method='LSODA', rtol=rtol, atol=atol)
    if not r.success:
        raise RuntimeError('the solver gave up: ' + r.message)
    return r.t, r.y.T


def moment(ts, v, level, rising=True):
    """When a reading first reaches `level` (straight line between the readings around it). None if never."""
    hit = np.nonzero(v >= level if rising else v <= level)[0]
    if not len(hit):
        return None
    i = hit[0]
    if i == 0:
        return float(ts[0])
    return float(ts[i - 1] + (level - v[i - 1]) * (ts[i] - ts[i - 1]) / (v[i] - v[i - 1])) if v[i] != v[i - 1] else float(ts[i])


def cut_parp(net, y):
    """The share of PARP that caspase-3 has cut: the second model's own readout of the cell's demolition."""
    c, p, b = y[..., net.ix['CPARP']], y[..., net.ix['PARP']], y[..., net.ix['PARP_C3']]
    return c / (c + p + b)


def cyto_out(net, y, whole):
    """The share of cytochrome c that has left the mitochondria."""
    return 1.0 - (y[..., net.ix['CytoCm']] + y[..., net.ix['M_hash_CytoCm']]) / whole
