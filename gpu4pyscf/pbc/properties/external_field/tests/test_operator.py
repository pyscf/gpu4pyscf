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

'''Model-level tests of links, field operators, branches and spin channels.

``model`` builds a small cell stub with S-orthonormal orbitals and
nontrivial AO links, so no AO integrals or SCF are needed.
'''
import json
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import cupy as cp
from cupyx.scipy.linalg import expm

from gpu4pyscf.pbc.properties.external_field import (
    FieldState, polarization, load_branch,
)
from gpu4pyscf.pbc.properties.external_field.channels import SpinFieldState, SpinLayout
from gpu4pyscf.pbc.properties.external_field.grad import (
    berry_force_weights, contract_berry_force,
)
from gpu4pyscf.pbc.properties.external_field.operator import orbital_gradient


def model(mesh=(3, 2, 1)):
    '''Synthetic cell, S-orthonormal orbitals and nontrivial AO links.'''
    lattice = np.array([[6., 0, 1.], [1., 7., 0], [0, 1., 8.]])
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T
    fractional = np.array(list(np.ndindex(mesh)))/np.array(mesh)
    kpts = fractional@reciprocal
    cell = SimpleNamespace(dimension=3, charge=0, vol=np.linalg.det(lattice),
        lattice_vectors=lambda: lattice, reciprocal_vectors=lambda: reciprocal,
        get_scaled_kpts=lambda k: k@np.linalg.inv(reciprocal),
        atom_charges=lambda: np.array([2.]), atom_coords=lambda: np.array([[1., 2., 3.]]))
    nk, nao, nocc = len(kpts), 4, 2
    rng = np.random.default_rng(42)
    s = np.broadcast_to(np.diag([1, 1.4, 2, 3]), (nk, nao, nao)).copy()
    c = np.stack([np.linalg.qr(np.eye(nao)+.04*(rng.normal(size=(nao, nao))
        + 1j*rng.normal(size=(nao, nao))))[0] for _ in kpts])
    c = c/np.sqrt(np.diagonal(s, axis1=1, axis2=2))[:, :, None]
    links = np.broadcast_to(s, (3, nk, nao, nao)).astype(complex).copy()
    # Momentum-transfer operators with nontrivial Berry phase/field response.
    for d in range(3):
        a = rng.normal(size=(nao, nao))+1j*rng.normal(size=(nao, nao))
        a = (a+a.conj().T)*.04
        links[d] = cp.asnumpy(cp.sqrt(cp.asarray(s))@expm(cp.asarray(1j*a))@cp.sqrt(cp.asarray(s)))
    return FieldState(cell, kpts, [.001, -.0007, .0003], ao_links=links), cp.asarray(c), cp.asarray(s), nocc


class KnownValues(unittest.TestCase):
    def test_duals_hermitian_and_gauge(self):
        state, c, s, nocc = model()
        co = c[:, :, :nocc]
        r = state.evaluate(co, s)
        for qp, qm in zip(r.data.dual_forward, r.data.dual_backward):
            cp.testing.assert_allclose(co.conj().swapaxes(-1, -2)@qp,
                                       np.broadcast_to(np.eye(nocc), (len(c), nocc, nocc)), atol=1e-12)
            cp.testing.assert_allclose(co.conj().swapaxes(-1, -2)@(qm-qp), 0, atol=1e-12)
        cp.testing.assert_allclose(r.hamiltonian, r.hamiltonian.conj().swapaxes(-1, -2), atol=1e-13)
        cp.testing.assert_allclose(r.hamiltonian@co, r.data.gradient, atol=1e-13)
        # An occupied gauge rotation only rotates the gradient.
        rng = np.random.default_rng(7)
        u = np.stack([np.linalg.qr(rng.normal(size=(nocc, nocc))+1j*rng.normal(size=(nocc, nocc)))[0] for _ in c])
        rotated = state.evaluate(co@cp.asarray(u), s, reference=r.phases)
        cp.testing.assert_allclose(rotated.polarization, r.polarization, atol=1e-13)
        cp.testing.assert_allclose(rotated.data.gradient, r.data.gradient@cp.asarray(u), atol=1e-12)

    def test_enthalpy_direction_derivative(self):
        # A general mesh and a Gamma-only mesh (strings of length one).
        for mesh in [(3, 2, 1), (1, 1, 1)]:
            with self.subTest(mesh=mesh):
                state, c, s, nocc = model(mesh)
                r = state.evaluate(c[:, :, :nocc], s)
                rng = np.random.default_rng(32)
                a = cp.asarray(rng.normal(size=c.shape)+1j*rng.normal(size=c.shape))
                a = a-a.conj().swapaxes(-1, -2)
                a[:, :nocc, :nocc] = 0
                a[:, nocc:, nocc:] = 0
                dc = c@a
                h = 1e-5
                plus = state.evaluate((c@cp.stack([expm(h*x) for x in a]))[:, :, :nocc], s, reference=r.phases)
                minus = state.evaluate((c@cp.stack([expm(-h*x) for x in a]))[:, :, :nocc], s, reference=r.phases)
                analytic = float(4/len(c)*cp.vdot(dc[:, :, :nocc], r.data.gradient).real)
                cp.testing.assert_allclose((plus.enthalpy-minus.enthalpy)/(2*h), analytic, rtol=1e-7, atol=1e-10)

    def test_singular_and_invalid_mesh(self):
        state, c, s, nocc = model()
        state.ao_links[:] = 0
        with self.assertRaises(np.linalg.LinAlgError):
            state.evaluate(c[:, :, :nocc], s)
        with self.assertRaises(ValueError):
            FieldState(state.cell, state.topology.kpts[:-1], [0, 0, 0])

    def test_trial_does_not_commit_branch(self):
        state, c, s, nocc = model()
        accepted = state.evaluate(c[:, :, :nocc], s)
        state.accept(accepted)
        branch = tuple(p.copy() for p in state.branch)
        state.evaluate(c[:, :, :nocc], s, reference=branch, with_hamiltonian=False)
        for actual, expected in zip(state.branch, branch):
            np.testing.assert_array_equal(actual, expected)
        self.assertIs(state.result, accepted)

    def test_branch_roundtrip_and_reset(self):
        state, c, s, nocc = model()
        with self.assertRaisesRegex(RuntimeError, 'Complete the polarization'):
            state.save_branch('branch.json', nocc)
        result = state.evaluate(c[:, :, :nocc], s)
        state.accept(result)
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/branch.json'
            state.save_branch(path, nocc)
            restored, _, _, _ = model()
            restored.load_branch(path)
            for actual, expected in zip(restored.branch, state.branch):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(restored.branch_nocc, nocc)
            # The mean-field helpers read the same state.
            mf = SimpleNamespace(cell=state.cell, kpts=state.topology.kpts, nocc=nocc,
                                 _field_state=state, _branch=state.branch, _result=result)
            np.testing.assert_array_equal(polarization(mf), result.polarization)
            self.assertIs(load_branch(mf, path), mf)
            self.assertEqual(mf._restart_path, path)
            # A file from another k mesh is rejected.
            data = json.loads(open(path).read())
            data['kpts'][0][0] += .1
            open(path, 'w').write(json.dumps(data))
            with self.assertRaises(ValueError):
                restored.load_branch(path)
        state.reset()
        self.assertIsNone(state.ao_links)
        self.assertIsNone(state.branch)
        self.assertIsNone(state.result)

    def test_active_only_skips_transverse_links(self):
        state, c, s, nocc = model(mesh=(3, 2, 2))
        # An oblique Cartesian field coupling exactly one lattice string.
        state.electric_field = np.linalg.solve(state.lattice, [.001, 0., 0.])
        state.active = np.array([0])
        state.gamma = -1j*state.topology.kmesh*(state.lattice@state.electric_field)/(4*np.pi)
        full = state.evaluate(c[:, :, :nocc], s)
        state.accept(full)
        original = state.ao_links.copy()
        state.ao_links[1:] = 0  # Any accidental inverse/phase evaluation must fail.
        partial = state.evaluate(c[:, :, :nocc], s, reference=full.phases, full_polarization=False)
        self.assertFalse(partial.polarization_complete)
        self.assertIsNone(partial.polarization)
        self.assertIsNone(partial.electronic)
        self.assertEqual(partial.data.links[1:], (None, None))
        self.assertEqual(partial.data.dual_forward[1:], (None, None))
        np.testing.assert_allclose(partial.enthalpy, full.enthalpy, atol=1e-14)
        cp.testing.assert_allclose(partial.data.gradient, full.data.gradient, atol=1e-13)
        cp.testing.assert_allclose(partial.hamiltonian, full.hamiltonian, atol=1e-13)
        for d in (1, 2):
            np.testing.assert_array_equal(partial.phases[d], full.phases[d])
        with self.assertRaises(np.linalg.LinAlgError):
            state.evaluate(c[:, :, :nocc], s)
        # A partial branch is not a valid restart file.
        state.accept(partial)
        with self.assertRaisesRegex(RuntimeError, 'Complete the polarization'):
            state.save_branch('branch.json', nocc)
        state.ao_links[:] = original
        restored = state.evaluate(c[:, :, :nocc], s, reference=state.branch)
        self.assertTrue(restored.polarization_complete)
        np.testing.assert_allclose(restored.polarization, full.polarization, atol=1e-13)

    def test_spin_channels_reduce_to_restricted_and_keep_gauges(self):
        state, c, s, nocc = model(mesh=(3, 2, 2))
        spin = SpinFieldState(state.cell, state.topology.kpts, state.electric_field,
                              ao_links=state.ao_links)
        restricted = state.evaluate(c[:, :, :nocc], s)
        result = spin.evaluate((c[:, :, :nocc], c[:, :, :nocc]), s)
        np.testing.assert_allclose(result.polarization, restricted.polarization, atol=2e-16)
        np.testing.assert_allclose(result.enthalpy, restricted.enthalpy, atol=2e-16)
        fock = cp.broadcast_to(cp.eye(c.shape[-1]), s.shape)
        gradient = orbital_gradient(c, nocc, fock, restricted.data.gradient)
        summed = sum(orbital_gradient(c, nocc, fock, r.data.gradient, occupation_weight=1)
                     for r in result.channels)
        cp.testing.assert_allclose(summed, gradient, atol=2e-14)
        # Opposite gauge phases on the two spins leave the polarization unchanged.
        phase = cp.exp(1j*cp.arange(len(c)))[:, None, None]
        gauged = spin.evaluate((c[:, :, :nocc]*phase, c[:, :, :nocc]*phase.conj()), s, result.phases)
        np.testing.assert_allclose(gauged.polarization, result.polarization, atol=1e-15)
        self.assertIs(spin.channels[0].ao_links, spin.channels[1].ao_links)
        spin.accept(result)
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/branch.json'
            spin.save_branch(path, (nocc, nocc))
            restored = SpinFieldState(state.cell, state.topology.kpts, state.electric_field,
                                  ao_links=state.ao_links)
            restored.load_branch(path)
            self.assertEqual(restored.branch_nocc, (nocc, nocc))
            for actual, expected in zip(restored.branch, spin.branch):
                for a, e in zip(actual, expected):
                    np.testing.assert_array_equal(a, e)
            # A corrupted file is rejected before any branch state changes.
            accepted = restored.branch
            data = json.loads(open(path).read())
            data['phases'][1][0] = [float('nan')]
            open(path, 'w').write(json.dumps(data))
            with self.assertRaises(ValueError):
                restored.load_branch(path)
            self.assertIs(restored.branch, accepted)

    def test_unequal_and_empty_spin_channel_force(self):
        state, c, s, _ = model(mesh=(3, 2, 2))
        rng = np.random.default_rng(191)
        derivative = cp.asarray(.01*(rng.normal(size=state.ao_links.shape)
                                    + 1j*rng.normal(size=state.ao_links.shape)))
        for counts in [(2, 1), (2, 0)]:
            with self.subTest(counts=counts):
                spin = SpinFieldState(state.cell, state.topology.kpts, state.electric_field,
                                      ao_links=state.ao_links.copy())
                co = tuple(c[:, :, :n] for n in counts)
                result = spin.evaluate(co, s)
                force = sum(contract_berry_force(berry_force_weights(st, ck), derivative)
                            for st, ck, n in zip(spin.channels, co, counts) if n)
                # Frozen-coefficient Berry force: minus the link derivative of the enthalpy.
                original = state.ao_links
                step = 1e-5
                for st in spin.channels:
                    st.ao_links = original+step*derivative
                plus = spin.evaluate(co, s, result.phases).enthalpy
                for st in spin.channels:
                    st.ao_links = original-step*derivative
                minus = spin.evaluate(co, s, result.phases).enthalpy
                np.testing.assert_allclose(force, -(plus-minus)/(2*step), atol=1e-11, rtol=3e-6)
                layout = SpinLayout(len(c), c.shape[-1], counts)
                values = tuple(cp.ones(shape, dtype=cp.complex128) for shape in layout.shapes)
                for x, y in zip(layout.unpack(layout.pack(values)), values):
                    cp.testing.assert_array_equal(x, y)


if __name__ == '__main__':
    print('Full tests for external-field links, operators and branches')
    unittest.main()
