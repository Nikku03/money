"""Pieces for experiment 65: the wave computer finds the poses, the quantum machine works out the energy.

The person, after experiment 64: "Use wave computer to do the docking poses, and quantum computer to calculate
the energy with each contact and overall".

Experiment 55 put the wave computer on docking: one Fourier correlation scores every way two proteins can sit
against each other, about a thousand times faster than one at a time. It found the crystal pose about half the
time with both sides cut out of the solved complex and never with the sides measured apart. Its verdict was that
the missing part is not speed but SCORING: shape overlap is not energy. This experiment supplies the scoring from
the other machine, and measures what that is worth.

The split of work
 - THE WAVE COMPUTER gives the poses, by experiment 55's own code, imported unchanged (bind_run.py: the receptor
   poured into 1.2 A cells with a skin worth +1 and a core worth -15, 2,628 turns, one correlation a turn, the
   hundred best answers 5 A apart, the ten best rounded). Nothing about the search is changed.
 - THE QUANTUM MACHINE gives the energy, in two layers, each a real calculation it can be checked on:
   (1) EACH CONTACT, from first principles. A contact is a pair of residues whose heavy atoms come within 4.5 A.
       Each residue is replaced by the smallest molecule carrying its chemistry (the table MODELS below, fixed
       before the run), the pair is placed at the distance measured in the pose, and the machine works out the
       ground-state energy of the pair and of each half in the same basis (counterpoise), all electrons in the
       valence space, from the molecule's own integrals (PySCF). The interaction energy is the difference. The
       machine is the tensor-network solver of experiments 47 to 50 (mol_lib.Molecule: one four-state unit an
       orbital, two qubits each, the electron counts built into the tables, a sweep solver), checked against the
       exact answer (full list) where that can be computed and against CCSD(T) where it cannot.
   (2) THE WHOLE INTERFACE, which is not the sum of its contacts. Three model molecules are put together, one
       in the middle and the other two touching it at right angles, and the machine works out the energy of the
       trio and of each pair inside the trio's own basis. The difference between the trio's energy and the sum of
       its three pairs is the three-body term: how wrong "add up the contacts" is, measured rather than assumed.

What is NOT claimed. A minimal basis is too small for dispersion and one standard orientation is not a contact's
own geometry, so these numbers are not accurate interaction energies: in the smallest basis the water dimer's
hydrogen bond comes out about a quarter of its real depth. The point is to measure how far the machine gets and
what it costs. Nothing here runs on a real quantum computer or on light, and nothing here is new to science.
"""

import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mol_lib import strings, build_tables, Molecule
import ground_lib as gl

HART = 627.5094740631        # kcal/mol in a hartree
BOHR = 0.529177210903        # A
EV = 27.211386245988         # eV in a hartree

# ---- the model molecules, fixed before the run (bond lengths from the standard structures) ----
WATER = (('O', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.9572)), ('H', (0.9266, 0.0, -0.2396)))
METHANE = (('C', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.087)), ('H', (1.0247, 0.0, -0.3623)),
           ('H', (-0.5124, 0.8874, -0.3623)), ('H', (-0.5124, -0.8874, -0.3623)))
FORMATE = (('C', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, -1.10)), ('O', (1.133, 0.0, 0.525)), ('O', (-1.133, 0.0, 0.525)))
AMMONIUM = (('N', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.03)), ('H', (0.9712, 0.0, -0.3433)),
            ('H', (-0.4856, 0.8411, -0.3433)), ('H', (-0.4856, -0.8411, -0.3433)))
# name -> (charge, frozen innermost orbitals, the atom whose distance to the partner's is measured)
MODELS = {'polar': (0, 1, 'O'), 'oily': (0, 1, 'C'), 'acid': (-1, 3, 'O'), 'base': (+1, 1, 'N')}

# every residue's class, fixed before the run
CLASS = {'ASP': 'acid', 'GLU': 'acid', 'LYS': 'base', 'ARG': 'base', 'HIS': 'base',
         'SER': 'polar', 'THR': 'polar', 'TYR': 'polar', 'ASN': 'polar', 'GLN': 'polar', 'TRP': 'polar',
         'CYS': 'polar', 'GLY': 'polar',
         'ALA': 'oily', 'VAL': 'oily', 'LEU': 'oily', 'ILE': 'oily', 'MET': 'oily', 'PHE': 'oily', 'PRO': 'oily'}
PAIRS = ('polar-polar', 'oily-polar', 'oily-oily', 'acid-base')     # the four the table is built for
DISTANCES = (2.8, 3.2, 3.6, 4.2, 5.0)
CUT = 4.5                     # A, what counts as a contact
# published free-atom polarisabilities, A^3, and first ionisation energies, eV
ALPHA = {'C': 1.76, 'N': 1.10, 'O': 0.802, 'S': 2.90, 'P': 3.63, 'SE': 3.77}
IONISE = {'C': 11.26, 'N': 14.53, 'O': 13.62, 'S': 10.36, 'P': 10.49, 'SE': 9.75}


# ---------------- the quantum machine, layer one: one contact from first principles ----------------

def _water(z, facing):
    """Water with its oxygen at (0,0,z). facing=+1: one O-H bond points at the partner, which lies at larger z
    (the hydrogen-bond donor). facing=-1: the two hydrogens point away from the partner (the acceptor)."""
    if facing > 0:
        return (('O', (0.0, 0.0, z)), ('H', (0.0, 0.0, z + 0.9572)), ('H', (0.9266, 0.0, z - 0.2396)))
    return (('O', (0.0, 0.0, z)), ('H', (0.7570, 0.0, z + 0.5861)), ('H', (-0.7570, 0.0, z + 0.5861)))


def _methane(z, facing):
    """Methane with its carbon at (0,0,z) and one C-H bond pointing at the partner (facing gives the direction)."""
    f = float(facing); o = -f
    return (('C', (0.0, 0.0, z)), ('H', (0.0, 0.0, z + f * 1.087)), ('H', (1.0247, 0.0, z + o * 0.3623)),
            ('H', (-0.5124, 0.8874, z + o * 0.3623)), ('H', (-0.5124, -0.8874, z + o * 0.3623)))


def _ammonium(z, facing):
    """Ammonium with its nitrogen at (0,0,z) and one N-H bond pointing at the partner."""
    f = float(facing); o = -f
    return (('N', (0.0, 0.0, z)), ('H', (0.0, 0.0, z + f * 1.03)), ('H', (0.9712, 0.0, z + o * 0.3433)),
            ('H', (-0.4856, 0.8411, z + o * 0.3433)), ('H', (-0.4856, -0.8411, z + o * 0.3433)))


def _formate(z, facing):
    """Formate with one oxygen at (0,0,z), that oxygen pointing at the partner (the C-O bond along the axis)."""
    f = float(facing)
    return (('O', (0.0, 0.0, z)), ('C', (0.0, 0.0, z - f * 1.25)),
            ('O', (0.9576, 0.0, z - f * 2.0535)), ('H', (-0.9900, 0.0, z - f * 1.7300)))


def place(a, b, d):
    """The two model molecules at distance d (between the atoms named in MODELS), each in the standard
    arrangement for that contact: the hydrogen-bond donor's O-H or N-H pointing at the partner, the acceptor's
    hydrogens turned away, and an oily contact made by one C-H bond from each side. Fixed before the run."""
    build = {'polar': _water, 'oily': _methane, 'acid': _formate, 'base': _ammonium}
    first = {'polar': +1, 'oily': +1, 'acid': +1, 'base': +1}
    second = {'polar': -1, 'oily': -1, 'acid': -1, 'base': -1}
    A = build[a](0.0, first[a])
    B = build[b](d, second[b])
    return tuple(A), tuple(B), MODELS[a][0] + MODELS[b][0], MODELS[a][1] + MODELS[b][1]


def integrals(atom, basis, charge=0, frozen=0, ghost=()):
    """One molecule's numbers: its orbitals, the energy rule in them, and Hartree-Fock. `ghost` atoms carry a
    basis and no nucleus, which is how a half is computed in the pair's own basis (counterpoise)."""
    from pyscf import gto, scf, ao2mo, mcscf
    spec = [(e, p) for e, p in atom] + [('ghost:' + e, p) for e, p in ghost]
    mol = gto.M(atom=spec, basis=basis, charge=charge, unit='Angstrom', verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.max_cycle = 300; mf.kernel()
    if not mf.converged:
        mf = mf.newton(); mf.kernel()
    assert mf.converged, 'Hartree-Fock did not settle'
    K = mol.nao - frozen; ne = mol.nelectron - 2 * frozen
    mc = mcscf.CASCI(mf, K, ne); h, ecore = mc.get_h1eff(); eri = ao2mo.restore(1, mc.get_h2eff(), K)
    return dict(h=h, eri=eri, ecore=float(ecore), mf=mf, nel=(ne // 2, ne // 2), K=K, frozen=frozen, mol=mol)


def machine_energy(P, chi, sweeps=4, seed=1, trace=None):
    """The quantum machine's lowest energy for that molecule, and what it cost."""
    t0 = time.time(); terms, al, n = strings(P['h'], P['eri'], P['ecore']); Ws, dims = build_tables(terms, n, al)
    built = time.time() - t0
    m = Molecule(Ws, dims, P['K'], win=P['K'], nelec=P['nel'], seed=seed)
    t1 = time.time(); seen = []
    for c in ([chi] if np.isscalar(chi) else chi):
        for _ in range(sweeps):
            m.sweep(c)
        seen.append((int(c), float(m.energy())))
        if trace is not None:
            trace.append((int(c), float(m.energy()), time.time() - t1))
    return dict(energy=float(m.energy()), steps=seen, qubits=2 * P['K'], numbers=m.numbers(), terms=len(terms),
                built=built, solved=time.time() - t1)


def standard(P, exact=True):
    """What chemistry gives for the same problem: Hartree-Fock, the exact answer (full list) and CCSD(T)."""
    from pyscf import fci, cc
    out = {'hf': float(P['mf'].e_tot)}
    if exact:
        f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; f.max_cycle = 600
        out['exact'] = float(f.kernel(P['h'], P['eri'], P['K'], P['nel'], ecore=P['ecore'])[0])
    try:
        c = cc.CCSD(P['mf'], frozen=P['frozen'] or None); c.max_cycle = 200; c.kernel()
        out['ccsd'] = float(c.e_tot) if c.converged else None
        out['ccsd_t'] = float(c.e_tot + c.ccsd_t()) if c.converged else None
    except Exception:
        out['ccsd'] = out['ccsd_t'] = None
    return out


def contact_energy(a, b, d, basis, chi, who='machine', sweeps=4, exact=False):
    """The interaction energy of one model contact, in kcal/mol: the pair less each half in the pair's own basis."""
    A, B, q, fr = place(a, b, d)
    whole = integrals(A + B, basis, charge=q, frozen=fr)
    halfA = integrals(A, basis, charge=MODELS[a][0], frozen=MODELS[a][1], ghost=B)
    halfB = integrals(B, basis, charge=MODELS[b][0], frozen=MODELS[b][1], ghost=A)
    out = {'K': whole['K'], 'qubits': 2 * whole['K']}
    if who == 'machine':
        E = [machine_energy(P, chi, sweeps) for P in (whole, halfA, halfB)]
        out['machine'] = (E[0]['energy'] - E[1]['energy'] - E[2]['energy']) * HART
        out['cost'] = dict(built=sum(e['built'] for e in E), solved=sum(e['solved'] for e in E),
                           numbers=max(e['numbers'] for e in E), terms=max(e['terms'] for e in E))
        out['parts'] = [e['energy'] for e in E]
    S = [standard(P, exact=exact) for P in (whole, halfA, halfB)]
    for k in ('hf', 'exact', 'ccsd_t'):
        if all(s.get(k) is not None for s in S):
            out[k] = (S[0][k] - S[1][k] - S[2][k]) * HART
    return out


# ---------------- the quantum machine, layer two: the whole interface, not contact by contact ----------------

def place3(a, b, c, d):
    """Three model molecules: the first in the middle, the other two touching it at distance d, at right angles
    to each other (b along z, c along x). The simplest arrangement in which a contact has a neighbour."""
    A, B, _, _ = place(a, b, d)
    _, C0, _, _ = place(a, c, d)
    C = tuple((e, (z, y, x)) for e, (x, y, z) in C0)         # swap z for x: the third molecule sits to the side
    return A, B, C, sum(MODELS[k][0] for k in (a, b, c)), sum(MODELS[k][1] for k in (a, b, c))


def three_body(a, b, c, d, basis, chi, sweeps=4, who='machine'):
    """Is the energy of three together the sum of the three pairs? Everything in the trio's own basis, so the
    difference is the three-body term itself and not a basis effect. kcal/mol."""
    A, B, C, q, fr = place3(a, b, c, d)
    q_, f_ = (lambda k: MODELS[k][0]), (lambda k: MODELS[k][1])
    pieces = {'ABC': (A + B + C, q, fr, ()),
              'A': (A, q_(a), f_(a), B + C), 'B': (B, q_(b), f_(b), A + C), 'C': (C, q_(c), f_(c), A + B),
              'AB': (A + B, q_(a) + q_(b), f_(a) + f_(b), C),
              'AC': (A + C, q_(a) + q_(c), f_(a) + f_(c), B),
              'BC': (B + C, q_(b) + q_(c), f_(b) + f_(c), A)}
    E = {}; cost = 0.0
    for k, (atom, charge, frozen, ghost) in pieces.items():
        P = integrals(atom, basis, charge=charge, frozen=frozen, ghost=ghost)
        if who == 'machine':
            r = machine_energy(P, chi, sweeps); E[k] = r['energy']; cost += r['built'] + r['solved']
        else:
            E[k] = standard(P, exact=False)['ccsd_t']
    whole = (E['ABC'] - E['A'] - E['B'] - E['C']) * HART
    pairs = ((E['AB'] - E['A'] - E['B']) + (E['AC'] - E['A'] - E['C']) + (E['BC'] - E['B'] - E['C'])) * HART
    return dict(whole=whole, pairs=pairs, three_body=whole - pairs, seconds=cost)


# ---------------- the poses, from the wave computer (experiment 55's own code) ----------------

def residues(A):
    """The heavy atoms grouped by residue: {(chain, number, name): indices into A}."""
    out = {}
    for i, (ch, num, nm) in enumerate(zip(A['chain'], A['resi'], A['resn'])):
        out.setdefault((ch, int(num), nm), []).append(i)
    return out


def pose_contacts(A, B, xyzA, xyzB, cut=CUT):
    """Every pair of residues, one from each side, whose heavy atoms come within `cut`: the pair's classes and
    the closest distance between them."""
    from scipy.spatial import cKDTree
    ra, rb = residues(A), residues(B)
    tree = cKDTree(xyzB)
    out = []
    for ka, ia in ra.items():
        near = tree.query_ball_point(xyzA[ia], cut)
        hit = {}
        for row, js in zip(ia, near):
            for j in js:
                d = float(np.linalg.norm(xyzA[row] - xyzB[j]))
                for kb, jb in rb.items():
                    if j in jb:
                        if d < hit.get(kb, 1e9):
                            hit[kb] = d
                        break
        for kb, d in hit.items():
            ca, cb = CLASS.get(ka[2]), CLASS.get(kb[2])
            if ca and cb:
                out.append((ka, kb, '-'.join(sorted((ca, cb))), d))
    return out


def table_energy(contacts, table):
    """A pose's energy from the table: each contact read off at the nearest distance in the table, added up."""
    tot = 0.0; used = 0; missing = 0
    for _, _, kind, d in contacts:
        if kind not in table:
            missing += 1; continue
        ds = sorted(table[kind]); near = min(ds, key=lambda x: abs(x - d))
        tot += table[kind][near]; used += 1
    return tot, used, missing
