"""An independent check with an established free library (block2): the same kind of table method, written by
others, with much larger tables and with the spin rule built in as well. Used only as a second opinion where the
full list is out of reach. Returns its energy at the larger table size and at the smaller one, so one can see how
much the reference itself still moves."""
import numpy as np, tempfile, os
def block2_energy(h, eri, ecore, bonds=(250, 500), scratch=None, threads=int(os.environ.get('OMP_NUM_THREADS', 4)), nelec=None):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    scratch = scratch or tempfile.mkdtemp(prefix="block2_")
    K = len(h); d = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2, n_threads=threads)
    d.initialize_system(n_sites=K, n_elec=K if nelec is None else sum(nelec), spin=0)
    mpo = d.get_qc_mpo(h1e=h, g2e=eri, ecore=ecore, iprint=0); ket = d.get_random_mps(tag="KET", bond_dim=bonds[0], nroots=1)
    e1 = d.dmrg(mpo, ket, n_sweeps=10, bond_dims=[bonds[0]] * 10, noises=[1e-4] * 4 + [1e-5] * 2 + [0] * 4, thrds=[1e-10] * 10, iprint=0)
    e2 = d.dmrg(mpo, ket, n_sweeps=8, bond_dims=[bonds[1]] * 8, noises=[1e-5] * 3 + [0] * 5, thrds=[1e-10] * 8, iprint=0)
    return float(e2), float(e1)
