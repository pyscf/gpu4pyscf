#!/usr/bin/env python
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

'''
Seminumerical exchange (SGX, also known as COSX) on the GPU.

The exchange matrix is computed on the grid of pyscf.sgx; J and the XC
potential come from the SCF class. s, p and d shells, Hartree-Fock and global
hybrid functionals.
'''

import pyscf
from gpu4pyscf import scf, dft
from gpu4pyscf.sgx import sgx_fit

mol = pyscf.M(
    atom='''
O   0.000   0.000   0.117
H  -0.757   0.000  -0.470
H   0.757   0.000  -0.470
''',
    basis='def2-svp',
    verbose=4)

mf = sgx_fit(scf.RHF(mol))
mf.kernel()

# A denser grid of pyscf.sgx (default level 2)
mf = sgx_fit(dft.RKS(mol, xc='b3lyp'))
mf.with_sgx.grids_level_i = mf.with_sgx.grids_level_f = 3
mf.kernel()

# J by density fitting, K by SGX
mf = sgx_fit(dft.RKS(mol, xc='b3lyp').density_fit())
mf.kernel()
