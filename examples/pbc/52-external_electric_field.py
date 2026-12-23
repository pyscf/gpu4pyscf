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

'''Homogeneous external electric field in periodic insulators.

The script solves one electric field in lithium hydride, then computes the
fixed-ion dielectric tensor and the Born effective charges of lithium hydride
and of an open-shell H3 crystal from the fields +/-E_x, +/-E_y, +/-E_z.

The basis sets and k meshes are small so that the script finishes in about
a minute. They are not converged. The example only illustrates the workflow.
'''

import numpy as np
from pyscf.pbc import gto
from gpu4pyscf.lib import logger
from gpu4pyscf.pbc.dft import KRKS, KUKS
from gpu4pyscf.pbc.properties.berry import polarization_difference
from gpu4pyscf.pbc.properties.external_field import add_external_field
from gpu4pyscf.pbc.properties.external_field.response import (
    susceptibility_from_polarization, dielectric_tensor, born_from_forces,
    born_from_polarization,
)


def krks(cell, xc, kmesh, mesh=None):
    '''Converged zero-field KRKS with fixed numerical settings.'''
    mf = KRKS(cell, cell.make_kpts(kmesh), xc=xc).multigrid_numint()
    if mesh is not None:
        mf._numint.mesh = np.asarray(mesh)
        mf._numint.allow_mesh_reduction = False
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('Zero-field KRKS did not converge')
    return mf


def kuks(cell, xc, kmesh, mesh=None):
    '''Converged zero-field KUKS with fixed numerical settings.'''
    mf = KUKS(cell, cell.make_kpts(kmesh), xc=xc).multigrid_numint()
    if mesh is not None:
        mf._numint.mesh = np.asarray(mesh)
        mf._numint.allow_mesh_reduction = False
    # KUHF.nelec counts the whole k mesh.
    mf.nelec = tuple(n * len(mf.kpts) for n in cell.nelec)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('Zero-field KUKS did not converge')
    return mf


def solve(mf, vector):
    '''Converge one electric field with the same settings for every sample.'''
    # solver='cg' and solver='newton' are supported as well.
    sample = add_external_field(mf, electric_field=vector, solver='scf')
    sample.conv_tol = 1e-11
    sample.conv_tol_grad = 1e-9
    sample.conv_tol_dm = 1e-8
    sample.max_cycle = 200
    sample.kernel()
    if not sample.converged:
        raise RuntimeError('External-field SCF did not converge')
    return sample


def response(mf, magnitude):
    '''Susceptibility, dielectric tensor and Born charges from six fields.

    Every field starts from the same zero-field reference. The lattice, the
    k mesh and the atom positions stay fixed; response.py only analyzes the
    converged samples.
    '''
    polarizations, forces = {}, {}
    for axis in range(3):
        for sign in (-1, 1):
            vector = np.zeros(3)
            vector[axis] = sign * magnitude
            sample = solve(mf, vector)
            polarizations[sign, axis] = sample.polarization()
            # Born charges need the forces, which are -dH/dR.
            forces[sign, axis] = -sample.Gradients().kernel()
    reference = add_external_field(mf, electric_field=np.zeros(3)).run().polarization()
    chi = susceptibility_from_polarization(
        [polarizations[1, axis] for axis in range(3)],
        [polarizations[-1, axis] for axis in range(3)],
        magnitude, mf.cell, reference)
    born = born_from_forces(
        [forces[1, axis] for axis in range(3)],
        [forces[-1, axis] for axis in range(3)],
        magnitude)
    return chi, dielectric_tensor(chi), born


def born_from_displacements(make_mf, cell, delta):
    '''Born charges from the polarization change under small displacements.

    This is the other definition of the Born charge, Omega*dP/dR at zero
    field. It does not use forces.
    '''
    reference = add_external_field(make_mf(cell), electric_field=np.zeros(3)).run().polarization()
    plus, minus = np.zeros((cell.natm, 3, 3)), np.zeros((cell.natm, 3, 3))
    for atom in range(cell.natm):
        for axis in range(3):
            for sign, target in ((1, plus), (-1, minus)):
                displaced = cell.copy()
                coords = cell.atom_coords()
                coords[atom, axis] += sign * delta
                displaced.set_geom_(coords, unit='Bohr')
                displaced.verbose = 0
                displaced.build()
                target[atom, axis] = add_external_field(
                    make_mf(displaced), electric_field=np.zeros(3)).run().polarization()
    return born_from_polarization(plus, minus, delta, cell, reference)


# Cartesian electric fields in Hartree atomic units: 1 a.u. = 51.422 V/Angstrom.
magnitude = 1e-4

# --------- lithium hydride
a = 7.6
lih = gto.Cell(
    a=np.array([[0., a / 2, a / 2], [a / 2, 0., a / 2], [a / 2, a / 2, 0.]]),
    atom=[['Li', [0., 0., 0.]], ['H', [a / 2, 0., 0.]]],
    unit='Bohr',
    basis='gth-szv',
    pseudo='gth-pbe',
    precision=1e-8,
    # verbose=5 also prints the timing lines of logger.timer.
    verbose=5,
)

# First converge the insulating, integer-occupied zero-field reference.
mf = krks(lih, 'pbe', [2, 2, 2], mesh=[45] * 3)
polarization_zero = add_external_field(mf, electric_field=np.zeros(3)).run().polarization()

field = np.array([0., 0., magnitude])
print('Zero-field KS energy (Hartree):', mf.e_tot)
print('Electric field (a.u.):', field)
ef = solve(mf, field)

# e_tot is the electric enthalpy; polarization includes electrons and ions.
print('KS energy       (Hartree):', ef.e_ks)
print('Field energy    (Hartree):', ef.e_field)
print('Electric enthalpy (Hartree):', ef.e_tot)
print('Total polarization (e/Bohr^2):', ef.polarization())
# Compare nearby states on the same Berry branch; the raw polarization of
# each state can differ by a polarization quantum.
delta_p = polarization_difference(ef.polarization(), polarization_zero, lih)
print('Induced polarization (e/Bohr^2):', delta_p)

cput0 = logger.init_timer(mf)
chi, epsilon, born = response(mf, magnitude)
logger.timer(mf, 'dielectric tensor and Born charges of lithium hydride', *cput0)
print('Susceptibility chi_ij = dP_i/dE_j:\n', chi)
print('Dielectric tensor epsilon_infinity:\n', epsilon)
print('Born effective charges Z*[A,i,j] = dF_Aj/dE_i:\n', born)
# No acoustic sum rule is imposed; this is the raw sum over the atoms.
print('Sum of the Born charges over the atoms:\n', born.sum(axis=0))

# --------- open-shell H3
# Collinear KUKS uses the same workflow. H3 has no published Born charges, so
# the result is checked for internal consistency instead.
h3 = gto.Cell(
    a=np.array([[7.1, .1, .2], [.2, 7.3, .1], [.1, .2, 7.5]]),
    atom=[['H', [2., 2., 2.]], ['H', [3.6, 2.1, 2.]], ['H', [2.7, 3.4, 2.2]]],
    unit='Bohr',
    basis='gth-dzv',
    pseudo='gth-pade',
    spin=1,
    precision=1e-8,
    verbose=5,
)
mf_h3 = kuks(h3, 'lda,vwn', [2, 1, 1], mesh=[35] * 3)
print('H3 occupied bands per spin:', add_external_field(
    mf_h3, electric_field=np.zeros(3)).run().nocc)

cput0 = logger.init_timer(mf_h3)
chi_h3, epsilon_h3, born_h3 = response(mf_h3, magnitude)
born_displaced = born_from_displacements(
    lambda displaced: kuks(displaced, 'lda,vwn', [2, 1, 1], mesh=[35] * 3), h3, 0.005)
_, _, born_weak = response(mf_h3, magnitude / 2)
logger.timer(mf_h3, 'dielectric tensor and Born charges of H3', *cput0)
print('H3 susceptibility chi_ij = dP_i/dE_j:\n', chi_h3)
print('H3 dielectric tensor epsilon_infinity:\n', epsilon_h3)
print('H3 Born effective charges Z*[A,i,j] = dF_Aj/dE_i:\n', born_h3)
# The charges also follow from the polarization change under displacements,
# they do not change when the field is halved, and they sum to zero over the
# atoms. No acoustic sum rule is imposed.
print('H3 max |Z*(forces) - Z*(displacements)|:', np.abs(born_h3 - born_displaced).max())
print('H3 max |Z*(E) - Z*(E/2)|:', np.abs(born_h3 - born_weak).max())
print('H3 max |sum of the Born charges over the atoms|:', np.abs(born_h3.sum(axis=0)).max())
