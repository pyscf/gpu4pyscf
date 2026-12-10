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

'''External-field mean-field interface on a stub, then small KRKS/KUKS systems.'''
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import cupy as cp
import pytest
from pyscf.pbc import gto

from gpu4pyscf.pbc.dft import KRKS, KUKS
from gpu4pyscf.pbc.properties.external_field import (
    add_external_field, scf_history, ExternalFieldKRKS,
)
from gpu4pyscf.pbc.properties.external_field.field_state import FieldState
from gpu4pyscf.pbc.properties.external_field.operator import OrbitalState
from gpu4pyscf.pbc.properties.external_field.optimizer import LineSearchError, rotation


class StubKRKS(KRKS):
    '''KRKS shell without integrals: only the mixin logic is exercised.'''
    # Bypass the production kpts descriptor, which owns a density-fitting object.
    kpts = None

    def __init__(self):
        self.cell = SimpleNamespace(spin=0)
        self.kpts = np.zeros((1, 3))
        self.conv_tol = 1e-10
        self.conv_tol_grad = 1e-8
        self.verbose = 0
        self._numint = object()
        self.converged = True
        self.max_cycle = 3
        self.callback = None
        self.scf_summary = {}

    def copy(self):
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        return obj

    def istype(self, name):
        return name == 'KRKS'

    def reset(self, cell=None):
        if cell is not None:
            self.cell = cell
        return self


def helium():
    '''Converged multigrid KRKS of He on a 2x2x2 mesh.'''
    cell = gto.M(a=np.eye(3)*5, atom='He 1 1 1', basis='cc-pvdz',
                 unit='Bohr', verbose=0, precision=1e-8)
    mf = KRKS(cell, cell.make_kpts([2, 2, 2]), xc='LDA,VWN')
    mf = mf.multigrid_numint()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


def hydrogen_kuks(multigrid=False, spin=1, atoms=None):
    '''Converged KUKS of a small H system on a 2x1x1 mesh.'''
    cell = gto.M(a=np.array([[7.1, .1, .2], [.2, 7.3, .1], [.1, .2, 7.5]]),
        atom=atoms or [('H', [2., 2., 2.]), ('H', [3.6, 2.1, 2.]), ('H', [2.7, 3.4, 2.2])],
        basis='gth-dzv', pseudo='gth-pade', spin=spin, unit='Bohr', precision=1e-10, verbose=0)
    cell.mesh = [35]*3
    mf = KUKS(cell, cell.make_kpts([2, 1, 1]), xc='LDA,VWN')
    # KUHF.nelec counts the whole k mesh.
    mf.nelec = tuple(n*len(mf.kpts) for n in cell.nelec)
    if multigrid:
        mf = mf.multigrid_numint()
        mf._numint.mesh = cell.mesh.copy()
        mf._numint.allow_mesh_reduction = False
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    mf.damp = .5
    if 0 in cell.nelec:
        # The ordinary occupation routine fails for an empty spin channel;
        # the external-field bootstrap handles it.
        mf = add_external_field(mf).run().undo_external_field()
    else:
        mf.kernel()
    assert mf.converged
    return cell, mf


class KnownValues(unittest.TestCase):
    def setUp(self):
        self.mf = StubKRKS()

    def test_add_external_field_preserves_backend_and_undo(self):
        ef = add_external_field(self.mf, [0, 0, .001])
        self.assertIsInstance(ef, KRKS)
        self.assertIsInstance(ef, ExternalFieldKRKS)
        self.assertFalse(hasattr(ef, '_scf'))
        self.assertIs(ef._numint, self.mf._numint)
        ef.max_cycle = 9
        plain = ef.undo_external_field()
        self.assertEqual(plain.max_cycle, 9)
        self.assertIs(plain.__class__, self.mf.__class__)
        # Applying another field keeps the orbitals and unwraps the old wrapper.
        replaced = add_external_field(ef, [.001, 0, 0], solver='cg')
        np.testing.assert_array_equal(replaced.electric_field, [.001, 0, 0])
        self.assertIs(replaced.undo_external_field().__class__, self.mf.__class__)

    def test_invalid_inputs_and_unsupported_operations(self):
        for field in [[np.nan, 0, 0], [0, 0], [0, 0, np.inf]]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    add_external_field(self.mf, field)
        with self.assertRaises(TypeError):
            add_external_field(object())
        with self.assertRaises(ValueError):
            add_external_field(self.mf, solver='berry')
        self.mf.smearing_method = 'fermi'
        with self.assertRaises(NotImplementedError):
            add_external_field(self.mf)
        del self.mf.smearing_method
        self.mf.cell.spin = 1
        with self.assertRaises(NotImplementedError):
            add_external_field(self.mf)
        self.mf.cell.spin = 0
        ef = add_external_field(self.mf)
        self.assertEqual(ef.solver, 'scf')
        self.assertEqual(ef.newton().solver, 'newton')
        self.assertEqual(add_external_field(self.mf, solver='ciah').solver, 'newton')
        for method in ('stress', 'Hessian', 'get_bands', 'as_scanner', 'to_cpu', 'to_gpu'):
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError):
                    getattr(ef, method)()

    def test_reset_releases_state(self):
        ef = add_external_field(self.mf)
        ef._branch = ef._initial_branch = (np.zeros(1),)
        ef.ao_links = object()
        ef.converged = True
        ef.reset()
        self.assertIsNone(ef._field_state)
        self.assertIsNone(ef._branch)
        self.assertIsNone(ef._initial_branch)
        self.assertFalse(hasattr(ef, 'ao_links'))
        self.assertFalse(ef.converged)

    def test_joint_convergence(self):
        ef = add_external_field(self.mf)
        result = SimpleNamespace(polarization=np.zeros(3))
        state = OrbitalState(1., 1., cp.zeros((1, 2, 2)), None, result, cp.zeros((1, 1, 1)))
        self.assertTrue(ef._is_converged(state, state))
        bad = state._replace(gradient=cp.ones((1, 1, 1)))
        self.assertFalse(ef._is_converged(bad, state))

    def test_cg_kernel_dispatch_and_failure_state(self):
        ef = add_external_field(self.mf, [.001, 0, 0], solver='cg')
        coeff = cp.eye(2, dtype=cp.complex128)[None]
        occ = cp.asarray([[2., 0.]])
        initial = object()
        accepted = []
        calls = []
        with mock.patch.object(ef, '_initialize_field', lambda c, o: c), \
                mock.patch.object(ef, 'evaluate_orbitals', lambda *args: initial), \
                mock.patch.object(ef, '_accept', lambda c, s: accepted.append((c, s))):
            def optimizer(controller, c):
                calls.append((controller, c))
                controller.converged = True
                controller.e_tot = -1.
                return c, initial
            ef.orbital_optimizer = optimizer
            self.assertEqual(ef.kernel(mo_coeff=coeff, mo_occ=occ), -1.)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(accepted), 2)
            self.assertTrue(ef.converged)

            def fail(controller, c):
                raise LineSearchError(c, initial)
            ef.orbital_optimizer = fail
            with self.assertRaises(LineSearchError):
                ef.kernel(mo_coeff=coeff, mo_occ=occ)
        self.assertIs(accepted[-1][1], initial)
        self.assertFalse(ef.converged)

    @pytest.mark.slow
    def test_zero_field_reduces_to_krks(self):
        mf = helium()
        ef = add_external_field(mf).run()
        self.assertTrue(ef.converged)
        self.assertIsInstance(ef.mo_coeff, cp.ndarray)
        self.assertLess(abs(ef.e_tot-mf.e_tot), 1e-12)
        cp.testing.assert_allclose(ef.make_rdm1(ef.mo_coeff, ef.mo_occ), mf.make_rdm1(),
                                   atol=1e-12, rtol=0)
        self.assertLess(abs(ef.e_field), 1e-15)

    @pytest.mark.slow
    def test_scf_cg_agreement_callback_and_restart(self):
        mf = helium()
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                results = []
                for solver in ('scf', 'cg'):
                    ef = add_external_field(mf, [0., 0., sign*1e-4], solver=solver)
                    ef.conv_tol, ef.conv_tol_grad, ef.conv_tol_dm = 1e-10, 1e-9, 1e-8
                    ef.max_cycle = 150
                    calls = []
                    if solver == 'scf':
                        # The callback keeps the protocol of the ordinary SCF driver.
                        ef.callback = lambda env: calls.append(env['cycle'])
                    ef.run()
                    self.assertTrue(ef.converged)
                    if solver == 'scf':
                        self.assertTrue(calls)
                        self.assertEqual(ef.history, [])
                    self.assertGreater(sign*ef.polarization()[2], 0)
                    # The field energy must agree with the reported polarization.
                    np.testing.assert_allclose(
                        ef.e_field, -mf.cell.vol*np.dot(ef.electric_field, ef.polarization()),
                        atol=1e-14, rtol=0)
                    results.append(ef)
                scf, cg = results
                np.testing.assert_allclose(scf.polarization(), cg.polarization(), atol=2e-10, rtol=0)
                cp.testing.assert_allclose(scf.make_rdm1(scf.mo_coeff, scf.mo_occ),
                                           cg.make_rdm1(cg.mo_coeff, cg.mo_occ), atol=2e-8, rtol=0)
                self.assertLess(abs(scf.e_tot-cg.e_tot), 1e-12)
                # A trial evaluation changes neither the accepted state nor the branch.
                direction = cp.full((len(scf.kpts), scf.mo_coeff.shape[-1]-scf.nocc, scf.nocc), .003)
                coeff = rotation(scf.mo_coeff, direction, 1., scf.nocc)[0]
                result, branch = scf._result, scf._branch
                trial = scf.evaluate_orbitals(coeff, branch)
                np.testing.assert_allclose(scf.energy_tot(trial[2]), trial[0], atol=1e-12, rtol=0)
                self.assertIs(scf._result, result)
                self.assertIs(scf._branch, branch)
                with self.assertRaisesRegex(ValueError, 'integer occupied projector'):
                    scf.energy_tot(.5*(trial[2]+scf.make_rdm1()))
                # Restart the SCF solver from the CG branch and orbitals.
                with tempfile.TemporaryDirectory() as folder:
                    path = f'{folder}/branch.json'
                    cg.save_branch(path)
                    restored = add_external_field(mf, cg.electric_field, solver='scf').load_branch(path)
                    restored.conv_tol_grad, restored.conv_tol_dm = 1e-9, 1e-8
                    restored.kernel(mo_coeff=cg.mo_coeff, mo_occ=cg.mo_occ)
                self.assertTrue(restored.converged)
                np.testing.assert_allclose(restored.polarization(), cg.polarization(), atol=2e-10, rtol=0)

    @pytest.mark.slow
    def test_iterations_evaluate_active_directions_only(self):
        mf = helium()
        events = []
        original = FieldState.evaluate

        def observe(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            events.append((kwargs.get('full_polarization', True), result))
            return result
        for solver in ('scf', 'cg'):
            with self.subTest(solver=solver):
                events.clear()
                with mock.patch.object(FieldState, 'evaluate', observe):
                    ef = add_external_field(mf, [0., 0., 1e-4], solver=solver)
                    if solver == 'scf':
                        ef.callback = scf_history
                    ef.conv_tol_grad, ef.conv_tol_dm, ef.max_cycle = 1e-9, 1e-8, 150
                    ef.kernel()
                self.assertTrue(ef.converged)
                self.assertFalse(ef._active_only)
                # Only the z strings are evaluated until the final completion step.
                self.assertTrue(events[0][0] and events[-1][0])
                partial = [r for full, r in events if not full]
                self.assertTrue(partial)
                self.assertTrue(all(r.data.links[:2] == (None, None) for r in partial))
                self.assertTrue(all(r.polarization is None for r in partial))
                self.assertTrue(ef._result.polarization_complete)
                self.assertTrue(all(p is not None for p in ef._field_state.branch))
                self.assertEqual(ef.polarization().shape, (3,))
                self.assertTrue(ef.history[-1]['polarization_complete'])
                self.assertTrue(all(row['polarization'] is None for row in ef.history[:-1]))

    @pytest.mark.slow
    def test_open_shell_solvers_coupled_hvp_and_restart(self):
        for multigrid in [False, True]:
            with self.subTest(multigrid=multigrid):
                self.check_open_shell_solvers(multigrid)

    def check_open_shell_solvers(self, multigrid):
        cell, mf = hydrogen_kuks(multigrid)
        field = np.array([1e-4, -7e-5, 3e-5])
        results = [add_external_field(mf, field, solver=solver).run() for solver in ('scf', 'cg', 'newton')]
        ef = results[-1]
        layout = ef._channel_layout
        coeff = layout.rotate(ef.mo_coeff, cp.full(int(layout.offsets[-1]), .002), 1.)
        accepted, branch = ef._result, ef._branch
        trial = ef.evaluate_orbitals(coeff, branch)
        self.assertLess(abs(ef.energy_tot(trial[2], ef._basis.hcore, trial[3]-ef._basis.hcore)-trial[0]), 1e-12)
        self.assertIs(ef._result, accepted)
        self.assertIs(ef._branch, branch)

        self.assertTrue(all(ef.converged and ef.nocc == (2, 1) for ef in results))
        for ef in results[1:]:
            np.testing.assert_allclose(ef.e_tot, results[0].e_tot, atol=3e-10, rtol=0)
            cp.testing.assert_allclose(ef.make_rdm1(), results[0].make_rdm1(), atol=3e-7, rtol=0)
            np.testing.assert_allclose(ef.polarization(), results[0].polarization(), atol=2e-8, rtol=0)
        ef = results[-1]
        # Newton also bootstraps an unconverged zero-field reference.
        fresh = mf.copy()
        fresh._nelec = None
        fresh.converged = False
        bootstrapped = add_external_field(fresh, field, solver='newton').run()
        self.assertTrue(bootstrapped.converged)
        self.assertEqual(bootstrapped._nelec, (4, 2))
        np.testing.assert_allclose(bootstrapped.e_tot, ef.e_tot, atol=3e-10, rtol=0)
        # Occupation and field guards.
        bad = mf.mo_occ.copy()
        bad[0, 0, 0] = .5
        with self.assertRaisesRegex(ValueError, 'integer'):
            add_external_field(mf, field).kernel(mo_coeff=mf.mo_coeff, mo_occ=bad)
        bad = mf.mo_occ.copy()
        bad[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'constant'):
            add_external_field(mf, field).kernel(mo_coeff=mf.mo_coeff, mo_occ=bad)
        with self.assertRaisesRegex(ValueError, 'Zener'):
            add_external_field(mf, [10., 0., 0.]).kernel()
        # The coupled KS+Berry HVP agrees with finite differences and is symmetric.
        rng = np.random.default_rng(712)
        size = int(ef._channel_layout.offsets[-1])
        x = cp.asarray(rng.normal(size=size)+1j*rng.normal(size=size))
        project = ef.spin_projector(ef.mo_coeff)
        x = project(x)
        x /= cp.linalg.norm(x)
        g, hop, diagonal = ef.gen_spin_g_hop(ef.mo_coeff)
        hx = hop(x)
        step = 2e-5
        plus = ef._channel_layout.rotate(ef.mo_coeff, x, step)
        minus = ef._channel_layout.rotate(ef.mo_coeff, x, -step)
        gp = ef.evaluate_orbitals(plus, ef._branch)[5]
        gm = ef.evaluate_orbitals(minus, ef._branch)[5]
        cp.testing.assert_allclose(hx, (gp-gm)/(2*step), atol=3e-7, rtol=3e-5)
        y = project(cp.asarray(rng.normal(size=x.size)+1j*rng.normal(size=x.size)))
        np.testing.assert_allclose(float(cp.vdot(x, hop(y)).real), float(cp.vdot(hx, y).real), atol=2e-8)
        # An alpha-only perturbation induces a beta response through J/XC.
        xa, xb = ef._channel_layout.unpack(x)
        coupled = ef._channel_layout.unpack(hop(ef._channel_layout.pack((xa, cp.zeros_like(xb)))))[1]
        self.assertGreater(float(cp.linalg.norm(coupled)), 1e-7)
        # Restart from the saved branch and orbitals; convert an SCF result to Newton.
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/branch.json'
            ef.save_branch(path)
            restarted = add_external_field(mf, field, solver='newton').load_branch(path)
            restarted.kernel(mo_coeff=ef.mo_coeff, mo_occ=ef.mo_occ)
            self.assertTrue(restarted.converged)
            np.testing.assert_allclose(restarted.polarization(), ef.polarization(), atol=2e-10)
            converted = results[0].newton().run()
            self.assertTrue(converted.converged)
            # A KRKS object rejects the two-channel branch file.
            restricted = KRKS(cell, mf.kpts, xc=mf.xc)
            restricted.cell = cell.copy()
            restricted.cell.spin = 0
            with self.assertRaisesRegex(ValueError, 'occupation channels'):
                add_external_field(restricted, field).load_branch(path)

    @pytest.mark.slow
    def test_closed_shell_reduction_and_empty_spins(self):
        cell, u = hydrogen_kuks(atoms=[('H', [2., 2., 2.]), ('H', [3.6, 2.1, 2.])], spin=0)
        r = KRKS(cell, u.kpts, xc=u.xc)
        r.conv_tol, r.conv_tol_grad = u.conv_tol, u.conv_tol_grad
        r.kernel()
        restricted = add_external_field(r, [0., 0., 1e-4], solver='newton').run()
        unrestricted = add_external_field(u, [0., 0., 1e-4], solver='newton').run()
        np.testing.assert_allclose(unrestricted.e_tot, restricted.e_tot, atol=2e-10, rtol=0)
        np.testing.assert_allclose(unrestricted.polarization(), restricted.polarization(), atol=1e-8)
        cp.testing.assert_allclose(unrestricted.make_rdm1().sum(axis=0), restricted.make_rdm1(), atol=2e-7)
        # A one-electron (or one-hole) system has one empty spin channel.
        for spin in [1, -1]:
            _, polarized = hydrogen_kuks(atoms=[('H', [2., 2., 2.])], spin=spin)
            for solver in ['scf', 'newton']:
                with self.subTest(spin=spin, solver=solver):
                    ef = add_external_field(polarized, [0., 0., 1e-4], solver=solver).run()
                    empty = 1 if spin == 1 else 0
                    self.assertTrue(ef.converged)
                    self.assertEqual(ef.nocc[empty], 0)
                    self.assertTrue(np.all(ef._result.channels[empty].electronic == 0))

    @pytest.mark.slow
    def test_open_shell_analytic_force_and_born_mixed_derivative(self):
        for multigrid in [False, True]:
            with self.subTest(multigrid=multigrid):
                self.check_open_shell_force(multigrid)

    def check_open_shell_force(self, multigrid):
        cell, mf = hydrogen_kuks(multigrid)
        field = np.array([0., 0., 1e-4])
        ef = add_external_field(mf, field, solver='newton').run()
        analytic = ef.Gradients().kernel()
        displacement = 1e-3
        energies, polarizations = [], []
        for sign in [-1, 1]:
            coords = cell.atom_coords().copy()
            coords[0, 2] += sign*displacement
            atoms = [(cell.atom_symbol(i), r) for i, r in enumerate(coords)]
            _, reference = hydrogen_kuks(multigrid, atoms=atoms)
            moved = add_external_field(reference, field, solver='newton')
            moved._initial_branch = ef._branch
            moved.kernel()
            energies.append(moved.e_tot)
            zero = add_external_field(reference, np.zeros(3), solver='newton').run()
            polarizations.append(zero.polarization()[2])
        np.testing.assert_allclose(analytic[0, 2], (energies[1]-energies[0])/(2*displacement),
                                   atol=2e-5, rtol=0)
        # The Born charge from forces, dF/dE, equals the one from displaced
        # polarizations, Omega*dP/dR.
        forces = [-add_external_field(mf, sign*field, solver='newton').run().Gradients().kernel()[0, 2]
                  for sign in [-1, 1]]
        z_force = (forces[1]-forces[0])/(2*field[2])
        z_polar = cell.vol*(polarizations[1]-polarizations[0])/(2*displacement)
        np.testing.assert_allclose(z_force, z_polar, atol=5e-3, rtol=0)


if __name__ == '__main__':
    print('Full tests for the external-field mean-field interface')
    unittest.main()
