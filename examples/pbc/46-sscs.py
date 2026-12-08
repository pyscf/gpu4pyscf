# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Neutral GTH water in a periodic SSCS dielectric (GPU only).

The separate solvent mesh must resolve both GTH core widths and the cavity.
Converge mesh and cell size for production; these are demonstration settings.
Only RKS/KRKS ground-state energies are supported, not gradients, electrolyte,
charged cells, all-electron sources or gate/dipole-correction combinations.
"""
from pyscf.pbc import gto
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.solvent import PCM

cell = gto.M(
    a=[[14., 0, 0], [0, 14., 0], [0, 0, 14.]], unit='Bohr',
    atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11',
    basis='gth-szv', pseudo='gth-pade', mesh=[91]*3,
    precision=1e-9, verbose=4)

vac = dft.RKS(cell, xc='pbe')  # Default FFTDF electrostatics.
# Optional Gaussian density fitting: vac = vac.density_fit()
vac.init_guess = '1e'  # Neutral starting DM in the AO overlap metric.
vac.conv_tol = 1e-9
e_vac = vac.kernel()
assert vac.converged

# Equivalent entries: PCM(vac, method='SSCS') or vac.PCM(method='SSCS').
# density_fit() may also be applied after PCM().
mf = vac.PCM(method='SSCS')
mf.with_solvent.mesh = (91, 91, 91)  # Odd mesh required by the first SCF bridge.
mf.with_solvent.eps = 78.3
mf.with_solvent.gamma_eff = 0.0     # Electrostatic-only example.
e_sol = mf.kernel(dm0=vac.make_rdm1())
assert mf.converged
print('Vacuum total energy (Ha):', e_vac)
print('Solvated total energy (Ha):', e_sol)
print('Relaxed solvation energy (Ha):', e_sol - e_vac)
print('Solvent correction at final DM (Ha):', mf.scf_summary['e_solvent'])
# The last two values differ because the electronic density relaxes.
print('Grid charge residual (e):', mf.with_solvent.info['q_net'])

# Model construction without attaching: solvent = PCM(cell, method='SSCS').
# k-point entry: dft.KRKS(cell, cell.make_kpts([2, 1, 1])).density_fit().PCM().
