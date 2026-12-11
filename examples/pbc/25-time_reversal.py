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

"""
Time reversal on a full k-point mesh.

There are two flags related to time reveral symmetry.
- kpts.time_reversal assumes that complex conjugation relates k and -k, which
  simplifies the integrals.
- mf.time_reversal_symmetry enforces physical time reversal (i sigma_y K) in SCF,
  which reverses both momentum and spin.

When kpts.time_reversal is enabled, the overlap, spin-free Fock, and density
matrices at -k are the complex conjugates of those at k. A pair of orbitals can
then be written as C(-k) = C(k).conj(). In collinear KUKS this relation
applies to alpha and beta separately, so the two spin densities can
differ. This is the usual setting for nonrelativistic KRKS and is also
appropriate for conventional collinear magnets in KUKS. For a magnetic
state, leave mf.time_reversal_symmetry off, even if the total magnetic
moment is zero.

In KUKS, mf.time_reversal_symmetry relates the beta Fock matrix at -k to the
complex conjugate of the alpha Fock matrix at k. An alpha orbital at k
and its beta partner at -k therefore have the same energy and conjugate
spatial coefficients, up to a phase. This symmetry requires equal
alpha and beta electron counts and no local magnetization.

In KGHF and KGKS, each orbital contains both spin components. When
kpts.time_reversal is enabled, complex conjugation acts on each component
in the chosen spin basis. mf.time_reversal_symmetry instead relates
spinors by C(-k) = U C(k).conj(), where U = i sigma_y sends the conjugated
spin components to (beta*, -alpha*). The density and Fock matrices at -k
are the conjugated matrices at k rotated by the same U.
For a nonmagnetic system with spin-orbit coupling, turn off
kpts.time_reversal and enable mf.time_reversal_symmetry. To allow a
general magnetic state with spin-orbit coupling, turn off both.

Time-reversed partners have equal energies and need equal occupations to
keep the density matrix symmetric. If the Fermi level falls on a degenerate
set of orbitals, integer filling can occupy one partner and leave the other
empty. With kpts.time_reversal enabled, this can trigger the warning below.

    Time-reversal symmetry in the k-sampling is broken. k/-k pairs have unequal occupations.

It means the density matrix breaks the symmetry assumed by the integrals.

Smearing gives equal occupations to equal-energy partners when they
share a chemical potential. Smearing is a useful starting point for
magnetic metals, when these flags are enabled.
"""

import numpy as np
from pyscf.pbc import gto
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.lib.kpts import KPointSampling

cell = gto.M(atom='He 0 0 0', a=np.eye(3)*4, basis='gth-szv',
             pseudo='gth-pade', mesh=[21]*3, verbose=0)

# KRKS uses kpts.time_reversal for the integrals and the restricted orbitals.
kpts = KPointSampling.from_mesh(cell, [3, 1, 1], time_reversal_symmetry=True)
krks = dft.KRKS(cell, kpts, xc='lda,vwn')
print('KRKS with k-point time reversal:', krks.kernel())

# Turning off kpts.time_reversal disables the k/-k shortcut in the integrals.
# With SCF time reversal on, KUKS solves the alpha Fock matrix at every k.
# The beta orbitals at -k have conjugated alpha coefficients and the same
# energies and occupations as their alpha partners at k.
kpts = KPointSampling.from_mesh(cell, [3, 1, 1], time_reversal_symmetry=False)
kuks = dft.KUKS(cell, kpts, xc='lda,vwn')
kuks.time_reversal_symmetry = True
print('KUKS with physical time reversal:', kuks.kernel())

# The integrals again skip the k/-k shortcut. For each distinct k/-k pair,
# KGKS solves at one point and builds the partner at the other by conjugating
# and swapping the spin components and negating the second one. The partners
# have the same energy.
kpts = KPointSampling.from_mesh(cell, [3, 1, 1], time_reversal_symmetry=False)
kgks = dft.KGKS(cell, kpts, xc='lda,vwn')
kgks.time_reversal_symmetry = True
print('KGKS with physical time reversal:', kgks.kernel())
