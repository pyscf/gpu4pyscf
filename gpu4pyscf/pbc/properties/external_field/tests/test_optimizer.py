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

'''Orbital CG, Berry/KS Hessians and the Newton solver, on models and He.'''
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import cupy as cp
import pytest
from cupyx.scipy.linalg import expm

from gpu4pyscf.pbc.properties.external_field import hessian, newton, optimizer
from gpu4pyscf.pbc.properties.external_field.hessian import BerryHessian, gen_g_hop
from gpu4pyscf.pbc.properties.external_field.operator import OrbitalState, adjoint
from gpu4pyscf.pbc.properties.external_field.optimizer import rotation
from gpu4pyscf.pbc.properties.external_field.tests.test_operator import model


class ModelController:
    '''Two-level model H = Tr(dm F) whose minimum is the first orbital.

    ``evaluate_orbitals`` returns the exact energy and gradient; the Newton
    tests replace the Hessian by the diagonal ``model_hessian``.
    '''
    nocc = 1
    max_cycle = 60
    max_stepsize = .15
    max_line_search = 25
    conv_tol_grad = 1e-8
    ah_max_cycle = 20
    ah_start_tol = .1
    ah_level_shift = 0.
    ah_lindep = 1e-14
    converged = False
    _initial_branch = 'initial'
    _numint = object()

    def __init__(self):
        self.references = []
        self.history = []
        self.diagnostics = []

    def evaluate_orbitals(self, c, reference=None):
        self.references.append(reference)
        f = cp.asarray([[[0., 0.], [0., 1.]]], dtype=cp.complex128)
        co = c[:, :, :1]
        dm = 2*co@co.conj().transpose(0, 2, 1)
        energy = float(cp.trace(dm[0]@f[0]).real)
        g = 4*c[:, :, 1:].conj().transpose(0, 2, 1)@f@co
        return OrbitalState(energy, energy, dm, f, SimpleNamespace(phases='trial'), g)

    def reference_state(self, state):
        return 'accepted'

    def _accept(self, c, state):
        self.mo_coeff = c
        self.branch = state[4].phases

    def _record(self, cycle, state, old, **info):
        self.history.append((state, old))
        self.diagnostics.append(info)

    def _is_converged(self, state, old):
        return float(cp.linalg.norm(state[5])) < 1e-8


def model_hessian(controller, coeff, state=None):
    '''Diagonal model Hessian with the signature of ``gen_g_hop``.'''
    fmo = adjoint(coeff)@state[3]@coeff
    gap = 4*(fmo[:, 1:, 1:].real-fmo[:, :1, :1].real)
    return state[5].ravel(), lambda x: (gap*x.reshape(1, 1, 1)).ravel(), gap.ravel()


def random_unitary(rng, n):
    return cp.linalg.qr(cp.asarray(rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))))[0]


def field_gradient(state, coeff, overlap, nocc, reference):
    '''Occupied/virtual rotation gradient of the Berry enthalpy.'''
    r = state.evaluate(coeff[:, :, :nocc], overlap, reference=reference)
    return (4/len(coeff)*coeff[:, :, nocc:].conj().swapaxes(-1, -2)@r.data.gradient).ravel()


class KnownValues(unittest.TestCase):
    def test_cg_decreases_model_energy_and_preserves_metric(self):
        angle = .3
        c = cp.asarray([[[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]]], dtype=cp.complex128)
        controller = ModelController()
        initial = controller.evaluate_orbitals(c)[0]
        controller.references = []
        final, state = optimizer.minimize(controller, c)
        self.assertTrue(controller.converged)
        self.assertLess(state[0], initial)
        cp.testing.assert_allclose(final.conj().transpose(0, 2, 1)@final, cp.eye(2)[None], atol=1e-12)
        # The first evaluation establishes the branch; trials follow the accepted one.
        self.assertEqual(controller.references[0], 'initial')
        self.assertTrue(all(r == 'accepted' for r in controller.references[1:]))
        self.assertTrue(all(s[0] <= old[0]+1e-13 for s, old in controller.history))

    def test_local_rotation_helpers(self):
        # Unequal occupied counts exercise virtual/occupied rotation packing.
        occ = cp.asarray([[2., 0., 0.], [2., 2., 0.]])
        dx = cp.asarray([.01+.02j, -.03+.01j, .02-.01j, .04+.03j])
        a = cp.zeros((2, 3, 3), dtype=cp.complex128)
        a[0, 1, 0], a[0, 2, 0], a[1, 2, 0], a[1, 2, 1] = dx
        a -= a.conj().transpose(0, 2, 1)
        expected = cp.stack([expm(ak) for ak in a])
        u = optimizer.update_rotate_matrix(dx, occ)
        cp.testing.assert_allclose(u, expected, atol=1e-14)
        cp.testing.assert_allclose(u.conj().transpose(0, 2, 1)@u,
                                   cp.broadcast_to(cp.eye(3), (2, 3, 3)), atol=1e-14)
        cp.testing.assert_allclose(optimizer.update_rotate_matrix(dx, occ, u0=u), u@u, atol=1e-14)
        c = cp.arange(24).reshape(2, 4, 3).astype(cp.complex128)
        cp.testing.assert_allclose(optimizer.rotate_mo(c, u), c@u, atol=1e-13)
        # The fixed-occupation adapter applies the same explicit rotation.
        rotated, u = optimizer.rotation(c[:1], dx[:2].reshape(1, 2, 1), 1., 1)
        cp.testing.assert_allclose(u, expected[:1], atol=1e-14)
        cp.testing.assert_allclose(rotated, c[:1]@expected[:1], atol=1e-13)

    def test_augmented_hessian_step(self):
        # Real-linear step: compare with the lowest eigenvector of the dense
        # augmented Hessian written in real arithmetic.
        matrix = cp.asarray([[2., .2, .4, .1], [.2, 3., .1, -.3],
                            [.4, .1, 4., .2], [.1, -.3, .2, 5.]])
        gradient = cp.asarray([.4, -.3, .2, .5])

        def pack(v):
            return v[:2]+1j*v[2:]

        def unpack(v):
            return cp.concatenate((v.real, v.imag))

        direction, info = newton.augmented_hessian_step(pack(gradient),
            lambda x: pack(matrix@unpack(x)), cp.asarray([2., 3.]), start_tol=1e-8)
        ah = cp.zeros((5, 5))
        ah[1:, 1:] = matrix
        ah[0, 1:] = ah[1:, 0] = gradient
        values, vectors = cp.linalg.eigh(ah)
        expected = vectors[1:, 0]/vectors[0, 0]
        cp.testing.assert_allclose(unpack(direction), expected, atol=1e-8)
        self.assertLessEqual(info['hvp_calls'], 4)
        self.assertAlmostEqual(info['ah_eigenvalue'], float(values[0]), delta=1e-10)
        self.assertLess(float(cp.vdot(pack(gradient), direction).real), 0)
        # Negative curvature still yields a descent direction.
        g, h = cp.asarray([.5, .3]), cp.asarray([-2., 1.])
        step, info = newton.augmented_hessian_step(g, lambda x: h*x, h)
        self.assertTrue(bool(cp.all(cp.isfinite(step))))
        self.assertLess(float(cp.vdot(g, step).real), 0)
        self.assertLess(info['ah_eigenvalue'], 0)

    def test_newton_accepts_only_decreasing_enthalpy_and_commits_branch(self):
        angle = .3
        c = cp.asarray([[[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]]], dtype=cp.complex128)
        controller = ModelController()
        initial = controller.evaluate_orbitals(c)[0]
        with mock.patch.object(newton, 'gen_g_hop', model_hessian):
            final, state = newton.minimize(controller, c)
        self.assertTrue(controller.converged)
        self.assertLess(state[0], initial)
        cp.testing.assert_allclose(adjoint(final)@final, cp.eye(2)[None], atol=1e-12)
        self.assertTrue(all(s[0] <= old[0]+1e-13 for s, old in controller.history))
        self.assertIs(controller.mo_coeff, final)
        self.assertEqual(controller.branch, state[4].phases)
        self.assertGreater(sum(r['hvp_calls'] for r in controller.diagnostics), 0)

    def test_stationary_newton_does_not_build_response(self):
        def unneeded(*args, **kwargs):
            raise AssertionError('unneeded HVP')
        controller = ModelController()
        c = cp.eye(2, dtype=cp.complex128)[None]
        with mock.patch.object(newton, 'gen_g_hop', unneeded):
            final, _ = newton.minimize(controller, c)
        self.assertTrue(controller.converged)
        self.assertIs(final, c)
        self.assertEqual(controller.diagnostics[0]['hvp_calls'], 0)

    def test_failed_line_search_keeps_last_accepted_orbitals(self):
        c = cp.eye(2, dtype=cp.complex128)[None]
        state = OrbitalState(0., 0., cp.eye(2)[None], cp.diag(cp.asarray([0., 1.]))[None],
                              SimpleNamespace(phases='accepted'), cp.ones((1, 1, 1), dtype=cp.complex128))
        controller = ModelController()
        controller.evaluate_orbitals = lambda *args, **kwargs: state

        def no_step(coeff, *args):
            return coeff+1, cp.eye(2)[None]
        # CG reports the raw error; Newton wraps it. Both keep the accepted state.
        with mock.patch.object(optimizer, 'rotation', no_step):
            with self.assertRaises(optimizer.LineSearchError) as error:
                optimizer.minimize(controller, c)
        with mock.patch.object(newton, 'rotation', no_step):
            with mock.patch.object(newton, 'gen_g_hop', model_hessian):
                with self.assertRaises(newton.NewtonError) as error:
                    newton.minimize(controller, c)
        self.assertIs(error.exception.coeff, c)
        self.assertIs(error.exception.state, state)
        self.assertIs(controller.mo_coeff, c)
        self.assertEqual(controller.branch, 'accepted')
        self.assertEqual(controller.history, [])
        self.assertFalse(controller.converged)

    def test_berry_hessian_direction_difference_and_real_symmetry(self):
        for kind in ['real', 'imaginary', 'complex']:
            with self.subTest(kind=kind):
                state, coeff, overlap, nocc = model(mesh=(3, 2, 2))
                reference = state.evaluate(coeff[:, :, :nocc], overlap)
                state.accept(reference)
                h = BerryHessian(state, coeff, nocc)
                rng = np.random.default_rng(76)
                x, y = [rng.normal(size=h.shape)+1j*rng.normal(size=h.shape) for _ in range(2)]
                if kind == 'real':
                    x = x.real
                elif kind == 'imaginary':
                    x = 1j*x.imag
                x, y = cp.asarray(x/np.linalg.norm(x)), cp.asarray(y/np.linalg.norm(y))
                analytic = h(x)
                for step in (2e-5, 1e-5):
                    plus, _ = rotation(coeff, x, step, nocc)
                    minus, _ = rotation(coeff, x, -step, nocc)
                    fd = (field_gradient(state, plus, overlap, nocc, reference.phases)
                          - field_gradient(state, minus, overlap, nocc, reference.phases))/(2*step)
                    cp.testing.assert_allclose(analytic, fd, atol=2e-10, rtol=2e-6)
                np.testing.assert_allclose(float(cp.vdot(x.ravel(), h(y)).real),
                                           float(cp.vdot(h(x), y.ravel()).real), atol=2e-12)
                self.assertIs(state.result, reference)
        # Without a coupled field direction the Berry Hessian vanishes.
        state.gamma[:] = 0
        state.active = []
        cp.testing.assert_allclose(BerryHessian(state, coeff, nocc)(x), 0, atol=1e-15)

    def test_berry_hessian_cached_links_and_gauge_covariance(self):
        state, coeff, overlap, nocc = model(mesh=(3, 2, 2))
        nv = coeff.shape[-1]-nocc
        rng = np.random.default_rng(97)
        x = cp.asarray(rng.normal(size=(len(coeff), nv, nocc))+1j*rng.normal(size=(len(coeff), nv, nocc)))
        fresh = BerryHessian(state, coeff, nocc)
        # The occupied links of an evaluated state are reused, not recomputed.
        data = state.evaluate(coeff[:, :, :nocc], overlap, with_hamiltonian=False).data
        with mock.patch.object(hessian, 'evaluate', side_effect=AssertionError('recomputed links')):
            cached = BerryHessian(state, coeff, nocc, data=data)
        cp.testing.assert_allclose(cached(x), fresh(x), atol=1e-12)
        self.assertIs(cached.data.inverse, data.inverse)
        # H(x) transforms with the occupied and virtual gauges.
        uo = cp.stack([random_unitary(rng, nocc) for _ in coeff])
        uv = cp.stack([random_unitary(rng, nv) for _ in coeff])
        gauged = cp.concatenate((coeff[:, :, :nocc]@uo, coeff[:, :, nocc:]@uv), axis=-1)
        hx = fresh(x).reshape(x.shape)
        actual = BerryHessian(state, gauged, nocc)((adjoint(uv)@x@uo).ravel())
        cp.testing.assert_allclose(actual.reshape(x.shape), adjoint(uv)@hx@uo, atol=2e-12, rtol=2e-9)

    def test_real_bvk_tangent_projection_and_rejections(self):
        for scaled in [np.array([[.2, 0, 0], [-.2, 0, 0]]), np.zeros((1, 3))]:
            with self.subTest(scaled=scaled.tolist()):
                rng = np.random.default_rng(86)
                nk, nocc, nv = len(scaled), 2, 2
                co = cp.broadcast_to(cp.eye(4)[:, :2], (nk, 4, 2))
                cv = cp.broadcast_to(cp.eye(4)[:, 2:], (nk, 4, 2))
                uo = cp.stack([random_unitary(rng, nocc) for _ in range(nk)])
                uv = cp.stack([random_unitary(rng, nv) for _ in range(nk)])
                c = cp.concatenate((co@uo, cv@uv), axis=-1)
                mf = SimpleNamespace(cell=SimpleNamespace(get_scaled_kpts=lambda k: scaled),
                    kpts=cp.asarray(scaled), nocc=nocc,
                    _basis=SimpleNamespace(overlap=cp.broadcast_to(cp.eye(4), (nk, 4, 4))))
                project = newton.RealBvKTangent(mf, c)
                x, y = [cp.asarray(rng.normal(size=(nk, nv, nocc))+1j*rng.normal(size=(nk, nv, nocc)))
                        for _ in range(2)]
                px = project(x).reshape(x.shape)
                cp.testing.assert_allclose(project(px), px.ravel(), atol=2e-14)
                np.testing.assert_allclose(float(cp.vdot(x.ravel(), project(y)).real),
                                           float(cp.vdot(project(x), y.ravel()).real), atol=2e-13)
                velocity = c[:, :, nocc:]@px@adjoint(c[:, :, :nocc])
                cp.testing.assert_allclose(velocity, velocity[project.negative].conj(), atol=2e-14)
                # The projection is gauge covariant.
                original = cp.concatenate((co, cv), axis=-1)
                p0 = newton.RealBvKTangent(mf, original)
                gx = adjoint(uv)@x@uo
                cp.testing.assert_allclose(project(gx).reshape(x.shape),
                    adjoint(uv)@p0(x).reshape(x.shape)@uo, atol=2e-14)
        # Meshes without k -> -k and non-invariant subspaces are rejected.
        mf = SimpleNamespace(cell=SimpleNamespace(get_scaled_kpts=lambda k: np.array([[.17, 0, 0]])),
            kpts=cp.zeros((1, 3)), nocc=1, _basis=SimpleNamespace(overlap=cp.eye(2)[None]))
        with self.assertRaisesRegex(ValueError, 'closed under'):
            newton.RealBvKTangent(mf, cp.eye(2)[None])
        scaled = np.array([[.2, 0, 0], [-.2, 0, 0]])
        mf = SimpleNamespace(cell=SimpleNamespace(get_scaled_kpts=lambda k: scaled),
            kpts=cp.asarray(scaled), nocc=1,
            _basis=SimpleNamespace(overlap=cp.broadcast_to(cp.eye(2), (2, 2, 2))))
        c = cp.stack((cp.eye(2), cp.asarray([[np.cos(.2), -np.sin(.2)], [np.sin(.2), np.cos(.2)]])))
        with self.assertRaisesRegex(ValueError, 'invariant orbital subspaces'):
            newton.RealBvKTangent(mf, c)

    @pytest.mark.slow
    def test_total_hessian_against_self_consistent_gradient(self):
        for multigrid in [False, True]:
            with self.subTest(multigrid=multigrid):
                from pyscf.pbc import gto
                from gpu4pyscf.pbc.dft import KRKS
                from gpu4pyscf.pbc.properties.external_field import add_external_field
                cell = gto.M(a=np.eye(3)*5, atom='He 1 1 1', basis='cc-pvdz',
                             unit='Bohr', precision=1e-9, verbose=0)
                cell.mesh = [35]*3
                mf = KRKS(cell, cell.make_kpts([2, 2, 2]), xc='LDA,VWN')
                if multigrid:
                    mf = mf.multigrid_numint()
                    mf._numint.mesh = cell.mesh.copy()
                    mf._numint.allow_mesh_reduction = False
                mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 150
                ef = add_external_field(mf, [0., 0., 1e-4]).run()
                self.assertTrue(ef.converged)
                g, hop, diagonal = gen_g_hop(ef)
                c = ef.mo_coeff.copy()
                shape = (len(c), c.shape[-1]-ef.nocc, ef.nocc)
                rng = np.random.default_rng(61)
                # 2^3 k points are TR invariant. MultiGrid supports real BvK
                # perturbations, while standard integration also tests complex ones.
                x = rng.normal(size=shape)
                if not multigrid:
                    x = x+1j*rng.normal(size=shape)
                x = cp.asarray(x/np.linalg.norm(x))
                analytic = hop(x)
                for step in (2e-4, 1e-4):
                    plus, _ = rotation(c, x, step, ef.nocc)
                    minus, _ = rotation(c, x, -step, ef.nocc)
                    fd = (ef.evaluate_orbitals(plus, reference=ef._branch)[5]
                          - ef.evaluate_orbitals(minus, reference=ef._branch)[5])/(2*step)
                    cp.testing.assert_allclose(analytic, fd.ravel(), atol=2e-7, rtol=2e-5)
                self.assertEqual(g.shape, diagonal.shape)
                self.assertEqual(g.shape, analytic.shape)
                cp.testing.assert_array_equal(c, ef.mo_coeff)

    @pytest.mark.slow
    def test_newton_agrees_with_scf_and_cg_and_restart(self):
        for multigrid in [False, True]:
            with self.subTest(multigrid=multigrid):
                self.check_newton_agreement(multigrid)

    def check_newton_agreement(self, multigrid):
        from pyscf.pbc import gto
        from gpu4pyscf.pbc.dft import KRKS
        from gpu4pyscf.pbc.properties.external_field import add_external_field
        cell = gto.M(a=np.array([[5., .2, .1], [.1, 5.3, .2], [.2, .1, 5.5]]),
            atom='He 1 1 1', basis='cc-pvdz', unit='Bohr', precision=1e-9, verbose=0)
        cell.mesh = [35]*3
        mf = KRKS(cell, cell.make_kpts([2, 2, 2]), xc='LDA,VWN')
        if multigrid:
            mf = mf.multigrid_numint()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-8, 100
        mf.kernel()
        self.assertTrue(mf.converged)
        field = [0., 0., 1e-4]
        results = [add_external_field(mf, field, solver=solver).run() for solver in ('scf', 'cg', 'newton')]
        self.assertTrue(all(ef.converged for ef in results))
        for ef in results[1:]:
            np.testing.assert_allclose(ef.e_tot, results[0].e_tot, atol=2e-10, rtol=0)
            cp.testing.assert_allclose(ef.make_rdm1(), results[0].make_rdm1(), atol=2e-7)
            cp.testing.assert_allclose(ef.polarization(), results[0].polarization(), atol=2e-8)
        ef = results[-1]
        # Full KS+Berry curvature must transform with arbitrary occupied/virtual
        # gauges. MultiGrid variations are projected before evaluating response.
        rng = np.random.default_rng(87)
        c, no = ef.mo_coeff, ef.nocc
        nv = c.shape[-1]-no
        uo = cp.stack([random_unitary(rng, no) for _ in c])
        uv = cp.stack([random_unitary(rng, nv) for _ in c])
        gauged = cp.concatenate((c[:, :, :no]@uo, c[:, :, no:]@uv), axis=-1)
        x = cp.asarray(rng.normal(size=(len(c), nv, no))+1j*rng.normal(size=(len(c), nv, no)))
        x = newton.response_projector(ef, c)(x).reshape(x.shape)
        hx = newton.gen_g_hop(ef, c)[1](x).reshape(x.shape)
        actual = newton.gen_g_hop(ef, gauged)[1](adjoint(uv)@x@uo).reshape(x.shape)
        cp.testing.assert_allclose(actual, adjoint(uv)@hx@uo, atol=2e-8, rtol=2e-6)
        self.assertTrue(all(r['enthalpy'] <= ef.history[i-1]['enthalpy']+1e-12
                           for i, r in enumerate(ef.history) if i))
        # Restart from the saved branch and orbitals; convert an SCF result to Newton.
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/branch.json'
            ef.save_branch(path)
            restarted = add_external_field(mf, field, solver='newton').load_branch(path)
            restarted.kernel(mo_coeff=ef.mo_coeff, mo_occ=ef.mo_occ)
        self.assertTrue(restarted.converged)
        self.assertTrue(restarted._result.polarization_complete)
        converted = results[0].newton()
        self.assertIsNone(converted._field_state)
        self.assertIsNotNone(results[0]._field_state)
        converted.kernel()
        self.assertTrue(converted.converged)
        np.testing.assert_allclose(converted.e_tot, ef.e_tot, atol=2e-10, rtol=0)

    @pytest.mark.slow
    def test_zero_field_newton_recovers_ordinary_solution_from_perturbed_orbitals(self):
        from pyscf.pbc import gto
        from gpu4pyscf.pbc.dft import KRKS
        from gpu4pyscf.pbc.properties.external_field import add_external_field
        cell = gto.M(a=np.eye(3)*5, atom='He 1 1 1', basis='cc-pvdz',
            unit='Bohr', precision=1e-9, verbose=0)
        cell.mesh = [35]*3
        mf = KRKS(cell, cell.make_kpts([2, 2, 2]), xc='LDA,VWN')
        mf = mf.multigrid_numint()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-8, 100
        mf.kernel()
        self.assertTrue(mf.converged)
        ef = add_external_field(mf, electric_field=[0., 0., 0.], solver='newton')
        rng = np.random.default_rng(88)
        x = cp.asarray(rng.normal(size=(len(mf.kpts), mf.mo_coeff.shape[-1]-1, 1)))
        perturbed, _ = rotation(mf.mo_coeff.astype(cp.complex128), x, .03, 1)
        ef.kernel(mo_coeff=perturbed, mo_occ=mf.mo_occ)
        self.assertTrue(ef.converged)
        self.assertGreater(sum(r['hvp_calls'] for r in ef.history), 0)
        np.testing.assert_allclose(ef.e_tot, mf.e_tot, atol=2e-10, rtol=0)
        cp.testing.assert_allclose(ef.make_rdm1(), mf.make_rdm1(), atol=2e-7)


if __name__ == '__main__':
    print('Full tests for the external-field orbital optimizers')
    unittest.main()
