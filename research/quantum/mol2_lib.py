"""Real molecules that are not a line of atoms: water and nitrogen (and small ones for checking).
The orbitals are the standard Hartree-Fock ones (PySCF). Unlike atoms on a line they have no natural order, and the
solver's units sit on a line, so the order is part of the design. Two orders, both fixed before the runs:
'energy' (lowest orbital first) and 'talk' (orbitals that interact most sit next to each other: the Fiedler order
of the exchange numbers). `frozen` innermost orbitals are kept full, the usual practice; the exact answer and the
standard methods are then computed for the same frozen problem."""
from mol_lib import *
WATER = lambda f=1.0: [('O', (0, 0, 0)), ('H', (0.9572 * f, 0, 0)), ('H', (0.9572 * f * np.cos(np.radians(104.52)), 0.9572 * f * np.sin(np.radians(104.52)), 0))]
N2 = lambda f=1.0: [('N', (0, 0, 0)), ('N', (0, 0, 1.098 * f))]
LIH = lambda f=1.0: [('Li', (0, 0, 0)), ('H', (0, 0, 1.596 * f))]

def molecule(atom, basis, frozen=0):
    from pyscf import gto, scf, ao2mo, mcscf
    mol = gto.M(atom=atom, basis=basis, unit='Angstrom', verbose=0); mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.max_cycle = 200; mf.kernel()
    if not mf.converged: mf = mf.newton(); mf.kernel()
    assert mf.converged
    K = mol.nao - frozen; ne = mol.nelectron - 2 * frozen; mc = mcscf.CASCI(mf, K, ne); h, ecore = mc.get_h1eff(); eri = ao2mo.restore(1, mc.get_h2eff(), K)
    return h, eri, float(ecore), mf, frozen, (ne // 2, ne // 2)

def order(h, eri, how):
    K = len(h)
    if how == 'energy': return np.arange(K)
    X = np.abs(np.einsum('ijji->ij', eri)); np.fill_diagonal(X, 0); w, v = np.linalg.eigh(np.diag(X.sum(1)) - X); return np.argsort(v[:, 1])
def reorder(h, eri, perm): return h[np.ix_(perm, perm)], eri[np.ix_(perm, perm, perm, perm)]

def refs(h, eri, ecore, mf, frozen, nel, exact=True):
    """The exact answer (full list, PySCF) and the standard chemistry approximations, for the same frozen problem."""
    from pyscf import fci, cc
    out = {'hf': mf.e_tot}
    if exact: f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; f.max_cycle = 400; out['exact'] = f.kernel(h, eri, len(h), nel, ecore=ecore)[0]
    try:
        c = cc.CCSD(mf, frozen=frozen or None); c.max_cycle = 200; c.kernel(); out['ccsd'] = c.e_tot if c.converged else None
        out['ccsd_t'] = c.e_tot + c.ccsd_t() if c.converged else None
    except Exception: out['ccsd'] = out['ccsd_t'] = None
    return out
def full_list2(K, nel): return comb(K, nel[0]) * comb(K, nel[1])
