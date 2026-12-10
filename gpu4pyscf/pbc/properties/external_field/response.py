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

'''Central differences of periodic electric-enthalpy response quantities.

All inputs use Hartree atomic units: P in e/bohr**2, E in Ha/(e bohr),
displacements in bohr, energies in Ha, and forces in Ha/bohr. Susceptibility
is chi = dP/dE and epsilon = I + 4*pi*chi. Born tensors have axes
(atom, polarization/field, displacement/force), so Z[A,i,j] = Omega*dP_i/dR_Aj
= dF_Aj/dE_i. No volume-per-atom scaling or Rydberg charge factor is applied.

These functions analyze already converged, fixed-cell samples. They do not
run SCF, relax ions, or apply tensor symmetrization/acoustic-sum corrections.
Nearest-branch matching requires nearby states; a multi-quantum trajectory
requires intermediate points before calling these central differences.
'''
import numpy as np

__all__ = ['susceptibility_from_polarization', 'dielectric_tensor',
           'born_from_polarization', 'born_from_forces', 'forces_from_enthalpy']


def _array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be real')
    value = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must be finite')
    return value


def _pair(plus, minus, name):
    plus, minus = _array(plus, name + '_plus'), _array(minus, name + '_minus')
    if plus.shape != minus.shape:
        raise ValueError(f'{name} plus/minus shapes must match')
    return plus, minus


def _steps(value, shape, name):
    value = _array(value, name)
    try:
        value = np.broadcast_to(value, shape)
    except ValueError as error:
        raise ValueError(f'{name} must broadcast to {shape}') from error
    if np.any(value <= 0):
        raise ValueError(f'{name} must be positive')
    return value


def _polarization_difference(plus, minus, cell, reference):
    from ..berry.polarization import polarization_difference
    reference = _array(reference, 'reference')
    if reference.shape != (3,):
        raise ValueError('reference must have shape (3,)')
    return np.array([
        polarization_difference(p, reference, cell)
        - polarization_difference(m, reference, cell)
        for p, m in zip(plus.reshape(-1, 3), minus.reshape(-1, 3))
    ]).reshape(plus.shape)


def susceptibility_from_polarization(plus, minus, electric_field, cell, reference):
    '''Return chi[i,j] = dP_i/dE_j from three Cartesian field pairs.

    plus/minus have shape (3 applied fields, 3 polarization components).
    electric_field is a positive scalar or three positive Cartesian magnitudes.
    Both signs are matched independently to the zero-field total polarization
    reference. Atomic positions and the lattice must be identical in all cases.
    '''
    plus, minus = _pair(plus, minus, 'polarization')
    if plus.shape != (3, 3):
        raise ValueError('field polarizations must have shape (3, 3)')
    electric_field = _steps(electric_field, (3,), 'electric_field')
    delta = _polarization_difference(plus, minus, cell, reference)
    return (delta / (2 * electric_field[:, None])).T


def dielectric_tensor(susceptibility):
    '''Return fixed-ion epsilon = I + 4*pi*chi, preserving the raw tensor.'''
    chi = _array(susceptibility, 'susceptibility')
    if chi.shape != (3, 3):
        raise ValueError('susceptibility must have shape (3, 3)')
    return np.eye(3) + 4 * np.pi * chi


def born_from_polarization(plus, minus, displacement, cell, reference):
    '''Return Z[A,i,j] = Omega*dP_i/dR_Aj at zero electric field.

    plus/minus contain TOTAL polarizations and have shape
    (natm, 3 Cartesian displacements, 3 polarization components). All atoms
    must be present in input order. displacement is positive and broadcasts
    to (natm, 3); it is the half-separation of each central-difference pair.
    Each displaced geometry must have the same fixed lattice as cell.
    '''
    plus, minus = _pair(plus, minus, 'polarization')
    if plus.shape != (cell.natm, 3, 3):
        raise ValueError('displaced polarizations must have shape (natm, 3, 3)')
    displacement = _steps(displacement, (cell.natm, 3), 'displacement')
    volume = float(cell.vol)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError('cell volume must be finite and positive')
    delta = _polarization_difference(plus, minus, cell, reference)
    return (volume * delta / (2 * displacement[:, :, None])).swapaxes(1, 2)


def born_from_forces(plus, minus, electric_field):
    '''Return Z[A,i,j] = dF_Aj/dE_i from three fixed-ion field pairs.

    plus/minus have shape (3 applied fields, natm, 3 force components).
    These are forces, not nuclear gradients. electric_field is a positive scalar or
    three Cartesian magnitudes. The same atom order is required in all cases.
    '''
    plus, minus = _pair(plus, minus, 'forces')
    if plus.ndim != 3 or plus.shape[0] != 3 or plus.shape[1] == 0 or plus.shape[2] != 3:
        raise ValueError('field forces must have shape (3, natm, 3)')
    electric_field = _steps(electric_field, (3,), 'electric_field')
    return ((plus - minus) / (2 * electric_field[:, None, None])).transpose(1, 0, 2)


def forces_from_enthalpy(plus, minus, displacement):
    '''Return F[A,j] = -dH/dR_Aj from self-consistent displaced energies.

    plus/minus have shape (natm, 3); displacement is positive and broadcasts
    to that shape. All samples must have the same fixed Cartesian field,
    lattice and discretization, and follow the same continuous Berry branch.
    '''
    plus, minus = _pair(plus, minus, 'enthalpy')
    if plus.ndim != 2 or plus.shape[0] == 0 or plus.shape[1] != 3:
        raise ValueError('displaced enthalpies must have shape (natm, 3)')
    displacement = _steps(displacement, plus.shape, 'displacement')
    return -(plus - minus) / (2 * displacement)
