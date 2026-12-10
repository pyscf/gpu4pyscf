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

'''Homogeneous periodic electric fields for collinear GPU KRKS/KUKS.

add_external_field() accepts neutral three-dimensional insulators on a
complete regular k mesh. Occupations are fixed integers: 0/2 for KRKS and
0/1 for each KUKS spin. Each spin occupied rank must be constant across k
points; unequal ranks and an empty spin channel are allowed. Smearing,
metals, spinors/SOC, stress and geometry scanners are outside this
interface.

Gamma-centered and off-gamma full meshes are supported. Berry AO links and
their analytic center derivatives use the same phase-compatible BvK supercell;
for shifted sampling, its dimensions can exceed the orbital k mesh. The
absolute k points must be commensurate with a finite BvK supercell.

Example:

>>> from gpu4pyscf.pbc.dft import KUKS
>>> from gpu4pyscf.pbc.properties.external_field import add_external_field
>>>
>>> mf = KUKS(cell, cell.make_kpts([2, 2, 2]), xc='PBE')
>>> ef = add_external_field(mf, electric_field=[0., 0., 1e-4], solver='scf')
>>> ef.kernel()                  # converges the zero-field bootstrap if needed
>>> polarization = ef.polarization()
>>> forces = -ef.Gradients().kernel()
>>> ef.save_branch('branch.json')

ef.e_ks is the ordinary KS total energy at the field-polarized density,
ef.e_field (internally FieldResult.enthalpy) is only -Omega * E.P, and
ef.e_tot = ef.e_ks + ef.e_field is the complete electric enthalpy.
Here P includes both electronic and ionic polarization.

Fields use Hartree atomic units, polarization is in e/bohr^2, and nuclear
gradients are in Ha/bohr. solver='cg' and solver='newton' (ciah alias)
minimize the same electric enthalpy. Newton uses full coupled KS+Berry HVPs;
all orbital rotations use the existing exact expm implementation.

The periodic KUHF/KUKS nelec property counts electrons over the entire
k mesh. When _nelec is unset, the external-field adapter configures
Nk * cell.nelec for the zero-field bootstrap. An explicit mf.nelec is
respected and must be divisible by Nk in each spin channel. If running the
ordinary zero-field KUKS kernel before add_external_field, set this
explicitly:

>>> mf.nelec = tuple(len(mf.kpts) * n for n in cell.nelec)
>>> mf.kernel()

Occupation multiplicities are inferred automatically: one weight-2 channel
for KRKS, two weight-1 channels for KUKS. Geometry AO links and their fused
Gaussian Fourier derivative optimizer are shared, while occupied links,
inverses, duals and Berry branches are spin resolved. Ionic polarization and
ionic external-field force are counted once. The ordinary KUKS response
retains cross-spin Hartree/XC coupling.

Use load_branch to restart a nearby state with identical lattice, atoms and
k points. KRKS legacy branch files remain readable; KUKS files store both
spin phases and occupied ranks. Incomplete or incompatible branches are
rejected. Trial evaluations do not advance the accepted branch.

>>> restarted = add_external_field(mf, electric_field=[0., 0., 1e-4], solver='newton')
>>> restarted.load_branch('branch.json')
>>> restarted.kernel(mo_coeff=ef.mo_coeff, mo_occ=ef.mo_occ)

Analytic forces require stationary field orbitals and the s/p/d/f AO Fourier
derivative backend. The response module analyzes converged total
polarization and force samples for susceptibility and Born effective charge:
Z[A,i,j] = Omega*dP_i/dR_Aj = dF_Aj/dE_i. It does not relax ions, change
atom order, symmetrize tensors or impose the acoustic sum rule.

undo_external_field() removes the mixin and retains current orbitals and
SCF settings. A temporary ordinary object is used only when a zero-field
bootstrap is needed; no secondary SCF object is stored.

mf.callback keeps the protocol of the ordinary SCF driver in every solver:
it receives the driver environment (mf, cycle, e_tot, norm_gorb, ...).
History tracking is optional:

>>> from gpu4pyscf.pbc.properties.external_field import scf_history
>>> ef.callback = scf_history
>>> ef.kernel()

CG/Newton record their optimizer diagnostics in history themselves.

energy_tot(dm) evaluates KS and Berry contributions for the same density.
The density must represent the fixed integer occupied projector. A different
valid projector is evaluated on the current Berry branch without committing
it; fractional or non-idempotent densities are rejected. For explicit orbital
trials use evaluate_orbitals(coeff, reference=...). It returns an
OrbitalState named tuple (enthalpy, e_ks, dm, fock, result, gradient);
the historical state[0] ... state[5] indexing remains supported.

Empty-spin occupation handling lives entirely in the external-field adapter
and its temporary bootstrap. The ordinary pbc/scf/kuhf.py is unchanged.
'''
from .scf import add_external_field, ExternalField, ExternalFieldSCF
from .krks import ExternalFieldKRKS
from .kuks import ExternalFieldKUKS
from .field_state import FieldState, FieldResult, polarization, save_branch, load_branch
from .channels import SpinFieldState
from .history import scf_history

__all__ = [
    'add_external_field', 'ExternalField', 'ExternalFieldSCF', 'ExternalFieldKRKS',
    'ExternalFieldKUKS', 'FieldState', 'FieldResult', 'SpinFieldState',
    'polarization', 'save_branch', 'load_branch', 'scf_history',
]
