"""A small iron-sulfur piece, built here from basic physics (PySCF; nothing downloaded): two irons bridged by two
sulfurs, the core of the smallest iron-sulfur clusters of proteins. `ligands=False` is the bare core [Fe2S2]2+
(4 atoms); `ligands=True` adds the four sulfur-hydrogen groups that stand in for the protein, [Fe2S2(SH)4]2-.
The shape is an idealised one of my own from typical bond lengths (Fe-Fe 2.70, Fe-S bridge 2.20, Fe-S outer 2.31,
S-H 1.34 angstrom; angles 110 and 100 degrees): flat, symmetric, not a published structure. Description: def2-SVP,
no relativity. Starting orbitals: the mean field with all ten iron d electrons unpaired and pointing the same way
(ROHF, total spin 5). The working centre: the ten iron 3d orbitals and the six 3p orbitals of the two bridging
sulfurs, picked from those orbitals by AVAS with the ten open orbitals kept whole (its option 3; 22 electrons in 16
orbitals = 32 qubits); every other electron stays frozen in the mean field's orbitals. (AVAS's default mixes open and
full orbitals: the exact energy with all spins parallel then came out 0.104 above the mean field's own, which cannot
be; found while setting up, before any reading was fixed.) Two sets of orbitals for the same 16-orbital problem (the exact energy is the
same; the tables' work is not): 'built', as AVAS gives them (spread over the atoms), and 'atom', the same sixteen
turned among themselves until each sits on one atom (Pipek-Mezey).
The numbers of the problem are kept in var/quantum_iron/ (outside git) so that every program starts from the same
ones; delete that folder to build them again.
For scale: the scientists' usual small test, [Fe2S2(SCH3)4]2-, has 30 electrons in 20 orbitals (the outer sulfurs'
bonds are in too), a published shape and a better description; the enzyme centre FeMoco has 76 orbitals."""
import os, json; from mol2_lib import *
HOME = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'var', 'quantum_iron'))
LABELS = ['0 Fe 3d', '1 Fe 3d', '2 S 3p', '3 S 3p']
def shape(ligands=False):
    c, s = np.cos(np.radians(55)), np.sin(np.radians(55)); y = np.sqrt(2.20 ** 2 - 1.35 ** 2); a = np.radians(335)
    at = [('Fe', (sx * 1.35, 0.0, 0.0)) for sx in (1, -1)] + [('S', (0.0, sy * y, 0.0)) for sy in (1, -1)]
    if ligands:
        outer = [(sx, sz, np.array([sx * (1.35 + 2.31 * c), 0.0, sz * 2.31 * s])) for sx in (1, -1) for sz in (1, -1)]
        at += [('S', tuple(S)) for _, _, S in outer] + [('H', tuple(S + 1.34 * np.array([sx * np.cos(a), 0.0, sz * np.sin(a)]))) for sx, sz, S in outer]
    return at
def piece(ligands=False, basis='def2-svp'):
    """K, (up, down) of the mean field, its energy, where each 'atom' orbital sits, and h, eri, ecore of both sets."""
    f = os.path.join(HOME, f"piece_{'lig' if ligands else 'core'}_{basis}.npz")
    if not os.path.exists(f):
        from pyscf import gto, scf, mcscf, ao2mo, lo; from pyscf.mcscf import avas
        mol = gto.M(atom=shape(ligands), basis=basis, charge=-2 if ligands else 2, spin=10, unit='Angstrom', verbose=0, max_memory=9000)
        mf = scf.ROHF(mol); mf.conv_tol = 1e-10; mf.max_cycle = 150; mf.level_shift = 0.3; mf.kernel()
        if not mf.converged: mf = mf.newton(); mf.kernel()
        assert mf.converged
        K, ne, mo = avas.avas(mf, LABELS, threshold=0.2, openshell_option=3, canonicalize=True, verbose=0); ne = int(round(ne)); nc = (mol.nelectron - ne) // 2; act = slice(nc, nc + K)
        mo2 = mo.copy(); mo2[:, act] = lo.PM(mol, mo[:, act]).kernel(); S = mf.get_ovlp(); names = [f"{mol.atom_symbol(i)}{i + 1}" for i in range(mol.natm)]
        w = np.array([[(mo2[lo_:hi, nc + j] * (S @ mo2[:, nc + j])[lo_:hi]).sum() for (_, _, lo_, hi) in mol.aoslice_by_atom()] for j in range(K)]); sits = [f"{names[int(r.argmax())]} {r.max():.2f}" for r in w]
        def numbers(c): mc = mcscf.CASCI(mf, K, ne); h, ecore = mc.get_h1eff(c); return h, ao2mo.restore(1, mc.get_h2eff(c), K), float(ecore)
        hb, eb, cb = numbers(mo); ha, ea, ca = numbers(mo2); os.makedirs(HOME, exist_ok=True)
        np.savez(f, K=K, up=(ne + 10) // 2, down=(ne - 10) // 2, hf=mf.e_tot, sits=np.array(sits), hb=hb, eb=eb, cb=cb, ha=ha, ea=ea, ca=ca, atoms=mol.natm, electrons=mol.nelectron, nao=mol.nao)
    z = np.load(f); return {'K': int(z['K']), 'nel': (int(z['up']), int(z['down'])), 'hf': float(z['hf']), 'sits': [str(x) for x in z['sits']], 'atoms': int(z['atoms']), 'electrons': int(z['electrons']), 'nao': int(z['nao']),
                            'built': (z['hb'], z['eb'], float(z['cb'])), 'atom': (z['ha'], z['ea'], float(z['ca']))}
def exact(h, eri, ecore, nel, roots=4, spin=None, tol=1e-11, cycles=800, seed=0, space=12, talk=False, start='random'):
    """The full list (PySCF): the lowest of `roots` states, each started from a random list. From its default start
    the program can stop on a higher state of another symmetry: it did here, 0.00128 above the lowest, which the
    whole 8,008 x 8,008 matrix confirmed (out/iron_run_easy_first.out). `spin` adds the usual penalty that pushes
    away every state whose total spin is not `spin` (used for the 19-million list, where states of other spin
    crowd the bottom). On that list a random start does not get anywhere (out/iron_ref_exact_random.out), so
    `start='plain'` uses the program's own start there: the arrangements of lowest energy, which in the atom-like
    orbitals have one iron's d electrons up and the other's down and belong to no one symmetry. Returns the lowest energy, its S(S+1), whether every state settled, and all the energies."""
    from pyscf import fci
    K = len(h); rng = np.random.default_rng(seed); ci0 = [x / np.linalg.norm(x) for x in rng.standard_normal((roots, comb(K, nel[0]), comb(K, nel[1])))]
    f = fci.direct_spin1.FCI(); f.conv_tol = tol; f.max_cycle = cycles; f.nroots = roots; f.max_memory = 11000; f.max_space = space; f.verbose = 5 if talk else 0
    if spin is not None: fci.addons.fix_spin_(f, shift=0.2, ss=spin * (spin + 1))
    es, cs = f.kernel(h, eri, K, nel, ci0=ci0 if start == 'random' else None, ecore=ecore); es = np.atleast_1d(es); cs = cs if roots > 1 else [cs]; i = int(np.argmin(es))
    return float(es[i]), float(fci.spin_op.spin_square(cs[i], K, nel)[0]), bool(np.all(f.converged)), [float(x) for x in es]
def block2_spin(h, eri, ecore, nelec, spin, bonds=(500, 1000), threads=int(os.environ.get('OMP_NUM_THREADS', 4))):
    """The independent program (block2, spin rule built in): the lowest state of total spin `spin`/2, at two table sizes."""
    import tempfile; from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    K = len(h); d = DMRGDriver(scratch=tempfile.mkdtemp(prefix="block2_"), symm_type=SymmetryTypes.SU2, n_threads=threads); d.initialize_system(n_sites=K, n_elec=sum(nelec), spin=spin)
    mpo = d.get_qc_mpo(h1e=h, g2e=eri, ecore=ecore, iprint=0); ket = d.get_random_mps(tag="KET", bond_dim=bonds[0], nroots=1)
    e1 = d.dmrg(mpo, ket, n_sweeps=12, bond_dims=[bonds[0]] * 12, noises=[1e-4] * 5 + [1e-5] * 3 + [0] * 4, thrds=[1e-10] * 12, iprint=0)
    if bonds[1] is None: return None, float(e1)
    e2 = d.dmrg(mpo, ket, n_sweeps=8, bond_dims=[bonds[1]] * 8, noises=[1e-5] * 3 + [0] * 5, thrds=[1e-10] * 8, iprint=0); return float(e2), float(e1)
def machine(h, eri, ecore, nel, seed, how='talk'):
    """Our solver's tables for these numbers, the orbitals put in order `how` along its line."""
    perm = order(h, eri, how); h2, e2 = reorder(h, eri, perm); terms, al, n = strings(h2, e2, ecore); Ws, dims = build_tables(terms, n, al)
    return Molecule(Ws, dims, len(h), win=len(h), nelec=nel, seed=seed), perm, len(terms), max(dims[::2])
def light(m, chi, last):
    """The lighter shaken schedule of speed_run.py: one shaken and one clean sweep a size, one more at the last size."""
    m.tol, m.kmax = 1e-5, 10; m.sweep(chi, noise=1e-3); m.tol, m.kmax = 1e-6, 14; m.sweep(chi)
    if last: m.sweep(chi)
