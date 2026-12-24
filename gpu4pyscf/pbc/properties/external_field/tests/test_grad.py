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

'''Berry forces, energy-weighted densities and the AO Fourier derivative backend.'''
import unittest

import numpy as np
import cupy as cp
import pytest
from pyscf.pbc import gto
from pyscf.pbc.df.ft_ao import ft_aopair_kpts

from gpu4pyscf.pbc.df.ft_ao_fused import FusedFTDerivativeOpt
from gpu4pyscf.pbc.gto.int1e import int1e_ovlp
from gpu4pyscf.pbc.properties.berry.overlap import KPointMesh, _commensurate_bvkmesh
from gpu4pyscf.pbc.properties.external_field import FieldState
from gpu4pyscf.pbc.properties.external_field.grad import (
    energy_weighted_density, berry_force_weights, contract_berry_force,
    analytic_berry_force,
)
from gpu4pyscf.pbc.properties.external_field.tests.test_operator import model


def cell_model(cart=False):
    '''Two He atoms with s/p/d/f shells; ``cart`` selects Cartesian AOs.'''
    return gto.M(a=np.array([[7., .3, .2], [.2, 8., .4], [.1, .2, 9.]]),
        atom='He .7 .8 .9; He 2.3 2.8 3.4', unit='Bohr',
        basis={'He': [[0, [.8, .7, .2], [.4, .3, 1.]], [1, [.6, 1.]],
                      [2, [.7, 1.]], [3, [.9, 1.]]]},
        cart=cart, precision=1e-10, verbose=0)


def independent_center_contraction(cell, weights, momenta, q, kpts, step=1e-4):
    '''Differentiate CPU PySCF Fourier values at fixed weights.'''
    weights = cp.asnumpy(weights)
    result = np.zeros((cell.natm, 3), dtype=complex)
    positions = cell.atom_coords()
    for atom in range(cell.natm):
        for axis in range(3):
            values = []
            for sign in (1, -1):
                displaced = cell.copy()
                coords = positions.copy()
                coords[atom, axis] += sign*step
                displaced.set_geom_(coords, unit='Bohr')
                displaced.build()
                values.append(ft_aopair_kpts(displaced, momenta, q=q, kptjs=kpts))
            derivative = (values[0]-values[1])/(2*step)
            result[atom, axis] = np.einsum('kgji,kgij->', weights, derivative)
    return result


class KnownValues(unittest.TestCase):
    def test_berry_force_against_frozen_coefficient_enthalpy_derivative(self):
        state, coeff, overlap, nocc = model(mesh=(3, 2, 2))
        co = coeff[:, :, :nocc]
        original = state.ao_links.copy()
        ref = state.evaluate(co, overlap)
        weights = berry_force_weights(state, co)
        rng = np.random.default_rng(51)
        derivative = cp.asarray(.01*(rng.normal(size=original.shape)
                                    + 1j*rng.normal(size=original.shape)))
        force = contract_berry_force(weights, derivative)
        h = 1e-5
        try:
            state.ao_links = original + h*derivative
            plus = state.evaluate(co, overlap, reference=ref.phases).enthalpy
            state.ao_links = original - h*derivative
            minus = state.evaluate(co, overlap, reference=ref.phases).enthalpy
        finally:
            state.ao_links = original
        np.testing.assert_allclose(force, -(plus-minus)/(2*h), rtol=2e-6, atol=1e-11)
        # The weights are invariant under occupied gauge rotations.
        u = cp.asarray(np.stack([np.linalg.qr(rng.normal(size=(nocc, nocc))
            + 1j*rng.normal(size=(nocc, nocc)))[0] for _ in co]))
        cp.testing.assert_allclose(berry_force_weights(state, co@u), weights, atol=1e-14)

    def test_energy_weighted_density_full_multiplier_and_gauge(self):
        state, coeff, overlap, nocc = model()
        co = coeff[:, :, :nocc]
        field_gradient = state.evaluate(co, overlap).data.gradient
        rng = np.random.default_rng(18)
        fock = cp.asarray(rng.normal(size=overlap.shape)+1j*rng.normal(size=overlap.shape))
        fock = (fock+fock.conj().swapaxes(-1, -2))*.5
        oo = co.conj().swapaxes(-1, -2)@fock@co
        expected = 2*co@oo@co.conj().swapaxes(-1, -2)
        actual = energy_weighted_density(co, fock, field_gradient)
        cp.testing.assert_allclose(actual, expected, atol=1e-13)
        # The full off-diagonal multiplier matters in a noncanonical gauge.
        diagonal = cp.zeros_like(oo)
        for k in range(len(co)):
            cp.fill_diagonal(diagonal[k], cp.diag(oo[k]))
        self.assertGreater(
            float(cp.linalg.norm(actual-2*co@diagonal@co.conj().swapaxes(-1, -2))), 1e-3)
        u = cp.asarray(np.stack([np.linalg.qr(rng.normal(size=(nocc, nocc))
            + 1j*rng.normal(size=(nocc, nocc)))[0] for _ in co]))
        cp.testing.assert_allclose(energy_weighted_density(co@u, fock, field_gradient@u),
                                   actual, atol=1e-13)

    def test_fused_center_derivative_against_cpu_finite_differences(self):
        # Single BvK cell (q=0), several k points and off-gamma sampling;
        # Cartesian and spherical AOs; a k subset and both blocking knobs.
        for cart, mesh, off_gamma in [(False, (1, 1, 1), False), (True, (2, 1, 1), False),
                                      (False, (2, 1, 1), True)]:
            with self.subTest(cart=cart, mesh=mesh, off_gamma=off_gamma):
                cell = cell_model(cart)
                kpts = cell.make_kpts(mesh)
                if off_gamma:
                    kpts = cell.get_abs_kpts(cell.get_scaled_kpts(kpts)+[.25, 0., 0.])
                topology = KPointMesh.from_ksampling(cell, kpts, mesh)
                bvkmesh = _commensurate_bvkmesh(cell, topology)
                # A subset of the mesh exercises exp(i k.L) with the full BvK cell.
                if mesh[0] > 1:
                    kpts = kpts[1:]
                momenta = np.array([[.13, -.17, .09], [-.19, .07, .12]])
                # The value backend requires q=0 for a single BvK cell.
                q = np.zeros(3) if mesh[0] == 1 else np.array([.03, -.02, .01])
                rng = np.random.default_rng(56)
                shape = (len(kpts), len(momenta), cell.nao, cell.nao)
                w = cp.asarray(rng.normal(size=shape)+1j*rng.normal(size=shape))
                fused = FusedFTDerivativeOpt(cell, bvkmesh)
                expected = independent_center_contraction(cell, w, momenta, q, kpts, step=5e-5)
                for block, kblock in [(1, 1), (2, 3)]:
                    actual = fused.contract(w, momenta, q=q, kpts=kpts,
                                            block_size=block, k_block_size=kblock)
                    cp.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
                cp.testing.assert_allclose(
                    fused.contract(cp.zeros_like(w), momenta, q=q, kpts=kpts), 0, atol=1e-15)
                # Translating every center differentiates only the Fourier phase.
                base = ft_aopair_kpts(cell, momenta, q=q, kptjs=kpts)
                translated = -1j*(momenta+q)[None, :, None, None, :]*base[..., None]
                expected_sum = np.einsum('kgji,kgija->a', cp.asnumpy(w), translated)
                cp.testing.assert_allclose(
                    fused.contract(w, momenta, q=q, kpts=kpts).sum(axis=0), expected_sum,
                    atol=2e-8, rtol=2e-8)

    def test_berry_force_adjoint_closing_links_and_k_blocks(self):
        for off_gamma in [False, True]:
            with self.subTest(off_gamma=off_gamma):
                cell = cell_model()
                kpts = cell.make_kpts([2, 2, 1])
                if off_gamma:
                    kpts = cell.get_abs_kpts(cell.get_scaled_kpts(kpts)+[.25, .25, 0.])
                state = FieldState(cell, kpts, [1e-4, -2e-4, 3e-4])
                coeff = cp.linalg.eigh(int1e_ovlp(cell, kpts))[1][:, :, :2]
                weights = berry_force_weights(state, coeff)
                analytic = analytic_berry_force(state, coeff, k_block_size=1)
                np.testing.assert_allclose(
                    analytic_berry_force(state, coeff, k_block_size=3), analytic, atol=2e-12)
                # The derivative optimizer is cached per geometry and released by reset().
                opt = state.get_ao_derivative_opt()
                self.assertIs(state.get_ao_derivative_opt(), opt)
                coords = cell.atom_coords()
                for atom, axis in [(0, 0), (1, 2)]:
                    links = []
                    for sign in (1, -1):
                        displaced = cell.copy()
                        positions = coords.copy()
                        positions[atom, axis] += sign*1e-4
                        displaced.set_geom_(positions, unit='Bohr')
                        displaced.build()
                        links.append(FieldState(displaced, kpts, state.electric_field).ao_links)
                    fd = contract_berry_force(weights, (links[0]-links[1])/2e-4)
                    np.testing.assert_allclose(analytic[atom, axis], fd, atol=2e-9, rtol=2e-5)
                state.reset()
                self.assertIsNot(state.get_ao_derivative_opt(), opt)

    def test_unsupported_angular_momentum(self):
        cell = gto.M(a=np.eye(3)*7, atom='He 1 1 1', unit='Bohr',
                     basis={'He': [[4, [1., 1.]]]}, verbose=0)
        with self.assertRaisesRegex(NotImplementedError, 'l <'):
            FusedFTDerivativeOpt(cell)

    @pytest.mark.slow
    def test_public_gradient_zero_field_gauge_and_enthalpy_difference(self):
        for multigrid in [False, True]:
            with self.subTest(multigrid=multigrid):
                self.check_public_gradient(multigrid)

    def check_public_gradient(self, multigrid):
        from gpu4pyscf.pbc.dft import KRKS
        from gpu4pyscf.pbc.properties.external_field import add_external_field
        a = 7.6
        cell = gto.M(a=np.array([[0., a/2, a/2], [a/2, 0., a/2], [a/2, a/2, 0.]]),
            atom=[('Li', [.031, .017, -.009]), ('H', [a/2, 0., 0.])],
            basis='gth-szv', pseudo='gth-pbe', unit='Bohr', precision=1e-10, verbose=0)
        cell.mesh = [45]*3
        field = np.array([1e-4, -2e-4, 3e-4])

        def make_mf(c):
            mf = KRKS(c, c.make_kpts([2, 2, 2]), xc='PBE')
            if multigrid:
                mf = mf.multigrid_numint()
                mf._numint.mesh = cell.mesh.copy()
                mf._numint.allow_mesh_reduction = False
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
            mf.damp = .5
            mf.kernel()
            self.assertTrue(mf.converged)
            return mf
        mf = make_mf(cell)
        # Zero field: the enthalpy gradient equals the ordinary KS gradient.
        zero = add_external_field(mf, electric_field=np.zeros(3)).run()
        np.testing.assert_allclose(zero.Gradients().kernel(), mf.Gradients().kernel(),
                                   atol=1e-10, rtol=0)
        ef = add_external_field(mf, electric_field=field).run()
        self.assertTrue(ef.converged)
        gradient = ef.Gradients()
        analytic = gradient.kernel()
        with self.assertRaises(NotImplementedError):
            gradient.get_stress()
        with self.assertRaises(NotImplementedError):
            gradient.as_scanner()
        # An occupied gauge rotation leaves the gradient unchanged.
        coeff = ef.mo_coeff.copy()
        rng = np.random.default_rng(88)
        u = cp.asarray(np.stack([np.linalg.qr(rng.normal(size=(ef.nocc, ef.nocc))
             + 1j*rng.normal(size=(ef.nocc, ef.nocc)))[0] for _ in coeff]))
        rotated = coeff.copy()
        rotated[:, :, :ef.nocc] = coeff[:, :, :ef.nocc]@u
        np.testing.assert_allclose(gradient.kernel(mo_coeff=rotated), analytic,
                                   atol=2e-10, rtol=0)
        self.assertIsNone(gradient.stress)
        cp.testing.assert_array_equal(ef.mo_coeff, coeff)
        # Finite differences of the enthalpy along two displacements.
        for atom, axis in [(0, 0), (1, 2)]:
            energies = []
            for sign in (1, -1):
                displaced = cell.copy()
                coords = cell.atom_coords()
                coords[atom, axis] += sign*1e-3
                displaced.set_geom_(coords, unit='Bohr')
                displaced.build()
                displaced.mesh = cell.mesh.copy()
                ff = add_external_field(make_mf(displaced), electric_field=field).run()
                self.assertTrue(ff.converged)
                energies.append(ff.evaluate_orbitals(ff.mo_coeff,
                    reference=ef._field_state.branch)[0])
            difference = (energies[0]-energies[1])/2e-3
            np.testing.assert_allclose(analytic[atom, axis], difference,
                                       atol=2e-7, rtol=1e-4)


if __name__ == '__main__':
    print('Full tests for external-field analytic forces')
    unittest.main()
