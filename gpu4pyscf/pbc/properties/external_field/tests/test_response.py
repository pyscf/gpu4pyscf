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

'''Response conventions, independent Berry branches and central differences.'''
import unittest
from types import SimpleNamespace

import numpy as np
from gpu4pyscf.pbc.properties.berry import polarization_quantum
from gpu4pyscf.pbc.properties.external_field.response import (
    susceptibility_from_polarization, dielectric_tensor,
    born_from_polarization, born_from_forces, forces_from_enthalpy,
)


def model_cell():
    '''Two-atom triclinic cell stub with the attributes the response module reads.'''
    lattice = np.array([[6., 0., 1.], [1., 7., 0.], [0., 1., 8.]])
    return SimpleNamespace(natm=2, vol=np.linalg.det(lattice),
                           lattice_vectors=lambda: lattice)


class KnownValues(unittest.TestCase):
    def setUp(self):
        self.cell = model_cell()

    def test_dielectric_axes_branch_and_four_pi(self):
        cell = self.cell
        chi = np.array([[.3, .01, .02], [.04, .4, .03], [.05, .06, .5]])
        field = np.array([1e-4, 2e-4, 3e-4])
        reference = np.array([.02, -.01, .03])
        plus = reference + field[:, None] * chi.T
        minus = reference - field[:, None] * chi.T
        # Each side may sit on a different polarization quantum.
        quantum = polarization_quantum(cell)
        plus += np.array([[1, -2, 0], [0, 1, 1], [-1, 0, 2]]) @ quantum
        minus += np.array([[0, 1, -1], [2, 0, 0], [0, -2, 1]]) @ quantum
        actual = susceptibility_from_polarization(plus, minus, field, cell, reference)
        np.testing.assert_allclose(actual, chi, atol=1e-12)
        np.testing.assert_allclose(dielectric_tensor(actual), np.eye(3) + 4*np.pi*chi)
        self.assertFalse(np.allclose(actual, actual.T))  # No hidden tensor symmetrization.

    def test_born_two_routes_ionic_charge_and_unsymmetric_axes(self):
        cell = self.cell
        # Include an ionic charge and a nonsymmetric electronic response. The
        # second atom balances the first without any imposed ASR correction.
        z = 2*np.eye(3) + np.array([[.1, .2, .3], [.4, .5, .6], [.7, .8, .9]])
        born = np.stack([z, -z])
        reference = np.array([.01, .02, .03])
        step = np.array([[.001, .002, .003], [.004, .005, .006]])
        delta = born.swapaxes(1, 2) * step[:, :, None] / cell.vol
        plus, minus = reference + delta, reference - delta
        quantum = polarization_quantum(cell)
        plus += np.arange(18).reshape(2, 3, 3) % 3 @ quantum
        minus -= np.arange(18, 36).reshape(2, 3, 3) % 2 @ quantum
        from_p = born_from_polarization(plus, minus, step, cell, reference)
        field = np.array([.0001, .0002, .0003])
        force0 = np.array([[.01, -.03, .05], [-.01, .03, -.05]])
        induced = born.transpose(1, 0, 2) * field[:, None, None]
        from_f = born_from_forces(force0 + induced, force0 - induced, field)
        np.testing.assert_allclose(from_p, born, atol=1e-10)
        np.testing.assert_allclose(from_f, born, atol=1e-12)
        np.testing.assert_allclose(from_p.sum(axis=0), 0, atol=1e-10)

    def test_enthalpy_force_sign_and_step(self):
        force = np.array([[.1, -.2, .3], [-.4, .5, -.6]])
        step = np.array([.001, .002, .003])
        # Symmetric quadratic energy terms cancel in the centered derivative.
        plus = -10 - force*step + 3*step**2
        minus = -10 + force*step + 3*step**2
        np.testing.assert_allclose(forces_from_enthalpy(plus, minus, step), force,
                                   atol=1e-12)

    def test_invalid_inputs(self):
        cell = self.cell
        for step in [0., -1e-3, np.nan, [1., 2.]]:
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    forces_from_enthalpy(np.zeros((2, 3)), np.zeros((2, 3)), step)
        with self.assertRaises(ValueError):
            born_from_forces(np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), .001)
        with self.assertRaises(ValueError):
            born_from_polarization(np.zeros((1, 3, 3)), np.zeros((1, 3, 3)),
                                   .001, cell, np.zeros(3))
        with self.assertRaises(ValueError):
            susceptibility_from_polarization(np.full((3, 3), np.nan),
                np.zeros((3, 3)), .001, cell, np.zeros(3))
        with self.assertRaises(ValueError):
            dielectric_tensor(np.zeros((3, 3), dtype=complex))


if __name__ == '__main__':
    print('Full tests for the external-field response module')
    unittest.main()
