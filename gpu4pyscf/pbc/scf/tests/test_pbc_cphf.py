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

import unittest

import cupy as cp
import numpy as np
from pyscf.pbc import gto

from gpu4pyscf.pbc import dft, scf
from gpu4pyscf.pbc.df import ft_ao
from gpu4pyscf.pbc.dft import multigrid_v2, multigrid_v3
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.scf import cphf
from gpu4pyscf.pbc.scf.j_engine import PBCJMatrixOpt
from gpu4pyscf.pbc.scf.rsjk import PBCJKMatrixOpt


def setUpModule():
    global cell, kpts
    cell = gto.M(
        atom='He .3 .2 .1; He 1.7 1.4 1.5',
        unit='Bohr',
        a=np.array([[5., .2, .1], [.1, 5.2, .2], [.2, .1, 5.4]]),
        basis={'He': [[0, (1.8, 1.)], [0, (.6, 1.)], [1, (.8, 1.)]]},
        mesh=[25] * 3,
        precision=1e-9,
        verbose=0,
    )
    kpts = KPointSampling.from_mesh(cell, [3, 1, 1])


def tearDownModule():
    global cell, kpts
    del cell, kpts


def make_mf(backend='gdf', xc='lda,vwn', auxbasis=None):
    mf = scf.KRHF(cell, kpts) if xc == 'HF' else dft.KRKS(cell, kpts, xc=xc)
    if backend == 'gdf':
        mf = mf.density_fit(auxbasis=auxbasis)
    elif backend == 'v2':
        mf._numint = multigrid_v2.MultiGridNumInt(cell)
    elif backend == 'v3':
        mf = mf.multigrid_numint()
    elif backend == 'rsjk':
        mf.rsjk = PBCJKMatrixOpt(cell)
        mf.j_engine = PBCJMatrixOpt(cell)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('Reference SCF did not converge')
    return mf


class KnownValues(unittest.TestCase):
    def test_real_linear_dense_oracle(self):
        rng = np.random.default_rng(12)
        nk, nv, no = 2, 2, 1
        n = nk * nv * no
        a = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * .03
        b = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * .03
        energy = cp.asarray([[-1., .2, .6], [-.8, .3, .7]])
        occ = cp.asarray([[2., 0., 0.]] * nk)
        gap = (energy[:, 1:, None] - energy[:, :1, None]).get().ravel()
        rhs = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        rhs[1] = rhs[0]  # dependent roots and a zero root exercise block QR
        rhs[2] = 0
        ac, bc = cp.asarray(a), cp.asarray(b)

        def vind(u):
            x = u.reshape(len(u), n)
            return (x @ ac.T + x.conj() @ bc.T).reshape(u.shape)

        real_basis = np.eye(2 * n).view(np.complex128)
        columns = gap * real_basis + real_basis @ a.T + real_basis.conj() @ b.T
        matrix = np.ascontiguousarray(columns).view(np.float64).T
        expected = np.linalg.solve(matrix, -rhs.view(np.float64).T).T
        expected = np.ascontiguousarray(expected).view(np.complex128)
        h1 = cp.asarray(rhs.reshape(3, nk, nv, no))
        result = cphf.solve(vind, energy, occ, h1, tol=1e-11)[0]
        np.testing.assert_allclose(result.get().reshape(3, n), expected, atol=1e-10)
        shifted = cphf.solve(vind, energy, occ, h1, tol=1e-11, level_shift=.5)[0]
        np.testing.assert_allclose(shifted.get(), result.get(), atol=1e-10)
        guessed = cphf.solve(vind, energy, occ, h1, tol=1e-11, mo10=result)[0]
        np.testing.assert_allclose(guessed.get(), result.get(), atol=1e-12)
        single = cphf.solve(vind, energy, occ, h1[0], tol=1e-11)[0]
        np.testing.assert_allclose(single.get(), result[0].get(), atol=1e-10)

    def test_unsupported_multigrid_combinations(self):
        mf = dft.KRKS(cell, kpts, xc='HF').multigrid_numint()
        with self.assertRaisesRegex(NotImplementedError, 'Hartree'):
            cphf.gen_vind(mf)
        mf = scf.KRHF(cell, kpts)
        mf._numint = multigrid_v3.MultiGridNumInt(cell)
        mf.rsjk = PBCJKMatrixOpt(cell)
        with self.assertRaisesRegex(NotImplementedError, 'batched'):
            cphf.gen_vind(mf)

    def test_real_gamma_callback_and_errors(self):
        energy = cp.asarray([[-1., 1.]])
        occ = cp.asarray([[2., 0.]])
        h1 = cp.asarray([[[[1.]]], [[[0.]]], [[[2.]]]])
        vind = lambda u: .2 * u.real
        u = cphf.solve(vind, energy, occ, h1, tol=1e-11)[0]
        np.testing.assert_allclose(u.get(), -h1.get() / 2.2, atol=1e-12)
        with self.assertRaises(NotImplementedError):
            cphf.solve(vind, energy, occ, h1, s1=cp.zeros_like(h1))
        with self.assertRaises(NotImplementedError):
            cphf.solve_withs1(vind, energy, occ, h1, h1)
        with self.assertRaises(ValueError):
            cphf.solve(vind, energy, occ * .5, h1)
        with self.assertRaises(ValueError):
            cphf.solve(vind, -energy, occ, h1)
        with self.assertRaises(RuntimeError):
            cphf.solve(lambda u: cp.full_like(u, cp.nan), energy, occ, h1)

    def check_kernel(self, backend, xc):
        mf = make_mf(backend, xc)
        rng = np.random.default_rng(41)
        nocc = int(cp.count_nonzero(mf.mo_occ[0]).get())
        shape = (3, len(mf.kpts), mf.cell.nao - nocc, nocc)
        u = cp.asarray((rng.normal(size=shape) + 1j * rng.normal(size=shape)) * .01)
        dm1 = cphf.make_rdm1(u, mf.mo_coeff, mf.mo_occ)
        if backend == 'v3':
            # Static real scalar perturbations preserve time reversal. The
            # v3 collocation kernel requires real image-space densities.
            for k, partner in mf.iter_kpt_pairs():
                if partner == k:
                    dm1[:, k] = dm1[:, k].real.copy()
                elif partner is not None:
                    dm1[:, partner] = dm1[:, k].conj()
        dm0 = mf.make_rdm1()
        response = mf.gen_response(singlet=None, hermi=1)
        actual = response(dm1)
        separate = cp.concatenate([response(d[None]) for d in dm1])
        np.testing.assert_allclose(actual.get(), separate.get(), atol=2e-8)
        errors = []
        for step in (1e-3, 3e-4):
            fd = cp.stack([(mf.get_veff(mf.cell, dm0 + step * d) -
                            mf.get_veff(mf.cell, dm0 - step * d)) / (2 * step)
                           for d in dm1])
            errors.append(float(cp.max(cp.abs(fd - actual))))
        self.assertLess(errors[-1], 2e-6, (backend, xc, errors))
        overlap = mf.get_ovlp()
        np.testing.assert_allclose(
            cp.einsum('xkpq,kqp->xk', dm1, overlap).get(), 0, atol=1e-12)

    def test_gdf_pbe0_kernel(self):
        self.check_kernel('gdf', 'pbe0')

    def test_gdf_hf_kernel(self):
        self.check_kernel('gdf', 'HF')

    def test_multigrid_v2_kernel(self):
        self.check_kernel('v2', 'pbe')

    def test_multigrid_v3_kernel(self):
        self.check_kernel('v3', 'pbe')

    def test_rsjk_kernel(self):
        self.check_kernel('rsjk', 'pbe0')

    def test_cosine_sine_external_potential(self):
        mf = make_mf('v3', 'lda,vwn')
        g = cell.reciprocal_vectors()[0]
        kernel = ft_ao.gen_ft_kernel(cell, mf.kpts)
        integrals = kernel(np.asarray([g, -g]), q=np.zeros(3))
        h1 = cp.stack([(integrals[:, 0] + integrals[:, 1]) * .5,
                       (integrals[:, 1] - integrals[:, 0]) / (2j)])
        orbo, orbv = cphf._orbitals(mf.mo_coeff, mf.mo_occ)
        b = orbv.swapaxes(-1, -2).conj() @ h1 @ orbo
        vind = cphf.gen_vind(mf)
        u = cphf.solve(vind, mf.mo_energy, mf.mo_occ, b, tol=1e-9)[0]
        dm1 = cphf.make_rdm1(u, mf.mo_coeff, mf.mo_occ)
        e2 = (4 / len(mf.kpts) * cp.einsum('xkai,ykai->xy', b.conj(), u).real).get()
        dm0 = mf.make_rdm1()
        h0 = mf.get_hcore()
        step = 3e-4

        def displaced(x, y):
            trial = mf.copy()
            trial.get_hcore = lambda *args, **kwargs: h0 + x * h1[0] + y * h1[1]
            trial.kernel(dm0=dm0)
            self.assertTrue(trial.converged)
            return trial.e_tot, trial.make_rdm1()

        for direction in range(2):
            field = np.eye(2)[direction] * step
            ep, dp = displaced(*field)
            em, dm = displaced(*(-field))
            np.testing.assert_allclose(
                ((dp - dm) / (2 * step)).get(), dm1[direction].get(), atol=2e-5)
            self.assertAlmostEqual((ep - 2 * mf.e_tot + em) / step**2,
                                   e2[direction, direction], delta=2e-5)
        energies = [displaced(x * step, y * step)[0]
                    for x, y in [(1, 1), (1, -1), (-1, 1), (-1, -1)]]
        cross = (energies[0] - energies[1] - energies[2] + energies[3]) / (4 * step**2)
        self.assertAlmostEqual(cross, e2[0, 1], delta=2e-5)


if __name__ == '__main__':
    print('Full tests for pbc cphf...')
    unittest.main()
