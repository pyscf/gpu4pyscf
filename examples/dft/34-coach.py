#!/usr/bin/env python

'''
COACH automatically includes VV10 and the three-body D4-ATM correction
in energies and nuclear derivatives.

Requires PySCF dispersion extension (pip install pyscf-dispersion).
'''

from pyscf import gto
from gpu4pyscf import dft

mol = gto.M(
    atom='''
O   0.   0.000   0.118
H   0.   0.755  -0.471
H   0.  -0.755  -0.471
''',
    basis='def2-tzvp',
)

mf = dft.RKS(mol)
mf.xc = 'COACH'
# LibXC supplies the HF mixing, range separation, and VV10 (b=5.5, C=0.01).
# PySCF automatically adds ATM using pyscf-dispersion with the COACH
# parameters.
mf.grids.atom_grid = (99, 590)
mf.grids.prune = None
mf.nlcgrids.atom_grid = (50, 194)
mf.nlcgrids.prune = dft.gen_grid.sg1_prune
mf.conv_tol = 1e-9
e_coach = mf.kernel()
print(f'Full COACH energy: {e_coach: .12f} Hartree')
print(f'D4-ATM correction: {mf.scf_summary["dispersion"]: .12f} Hartree')

# The gradient includes VV10, grid response, and the ATM correction.
grad = mf.Gradients()
grad.grid_response = True
print('Full COACH gradient (Hartree/Bohr):')
print(grad.kernel())
