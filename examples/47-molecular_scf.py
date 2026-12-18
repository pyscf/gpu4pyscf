# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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
#
# Author: Jiashu Liang <jsliang25@gmail.com>
#

"""Compare molecular SCF solvers (ODIIS, SSSCF_FAST, and SSSCF) on stretched H2."""

import cupy as cp
from pyscf import gto
from gpu4pyscf import scf

mol = gto.M(atom='H 0 0 0; H 0 0 3.0', unit='Angstrom', basis='sto-3g')
rhf = scf.RHF(mol)
rhf.kernel()
# Start each UHF calculation with identical alpha and beta densities.
dm = rhf.make_rdm1() * .5
dm0 = cp.stack((dm, dm))

# ODIIS damps unstable steps while preserving initial spin symmetry.
mf = scf.UHF(mol)
mf.DIIS = scf.ODIIS
print('ODIIS (Ha):', mf.kernel(dm0=dm0), 'converged:', mf.converged)

# SSSCF_FAST applies a 0.015 rad Cycle-1 frontier rotation to break symmetry.
fast = scf.ssscf_fast(scf.UHF(mol), break_symmetry=True, symmetry_seed=.015)
print('SSSCF_FAST (Ha):', fast.kernel(dm0=dm0), 'converged:', fast.mf.converged)
print('Switched to GDM:', fast.switched_to_gdm)
# Recover the underlying UHF object before running Gradients() or Hessian().
mf_fast = fast.undo_ssscf_fast()
print('UHF gradient norm:', float(cp.linalg.norm(mf_fast.nuc_grad_method().kernel())))

# SSSCF preserves trajectory symmetry and runs a bounded stationary screen.
solver = scf.ssscf(scf.UHF(mol))
solver.max_probe_evals = 8
print('SSSCF (Ha):', solver.kernel(dm0=dm0), 'converged:', solver.mf.converged)
print('Stationary probes:', solver.n_probes)
mf_ssscf = solver.undo_ssscf()
