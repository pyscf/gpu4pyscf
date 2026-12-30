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

from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.properties import berry, dielectric
from gpu4pyscf.pbc.scf.j_engine import PBCJMatrixOpt
from gpu4pyscf.pbc.scf.rsjk import PBCJKMatrixOpt


def setUpModule():
    global cell, kpts, mf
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
    mf = dft.KRKS(cell, kpts, xc='lda,vwn').multigrid_numint()
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.kernel()


def tearDownModule():
    global cell, kpts, mf
    del cell, kpts, mf


class KnownValues(unittest.TestCase):
    def test_covariant_position(self):
        r_cov = dielectric.eval_covariant_position(mf)
        nocc = r_cov.shape[-1]
        co, cv = mf.mo_coeff[:, :, :nocc], mf.mo_coeff[:, :, nocc:]
        rng = np.random.default_rng(7)
        u = cp.asarray(rng.normal(size=r_cov.shape[1:]) +
                       1j * rng.normal(size=r_cov.shape[1:]))
        step = 1e-5
        mf_p, mf_m = mf.copy(), mf.copy()
        mf_p.mo_coeff = mf.mo_coeff.copy()
        mf_m.mo_coeff = mf.mo_coeff.copy()
        mf_p.mo_coeff[:, :, :nocc] = co + step * (cv @ u)
        mf_m.mo_coeff[:, :, :nocc] = co - step * (cv @ u)
        dp = berry.polarization_difference(
            berry.eval_polarization(mf_p), berry.eval_polarization(mf_m), cell)
        fd = -cell.vol * dp / (2 * step)
        analytic = (4 / len(kpts) *
                    cp.einsum('bkai,kai->b', r_cov.conj(), u).real).get()
        np.testing.assert_allclose(analytic, fd, atol=2e-7)

    def test_cubic_silicon(self):
        # Conventional cubic cell keeps the 3-direction PEAD stencil cubic.
        a = 10.26
        fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        positions = np.vstack([fcc, fcc + .25]) * a
        si = gto.M(atom=[('Si', r) for r in positions], a=np.eye(3) * a,
                   basis='gth-szv', pseudo='gth-pade', unit='Bohr',
                   mesh=[29] * 3, precision=1e-9, verbose=0)
        kmf = dft.KRKS(
            si, KPointSampling.from_mesh(si, [2] * 3), xc='lda,vwn'
        ).multigrid_numint()
        kmf.conv_tol = 1e-13
        kmf.conv_tol_grad = 1e-10
        kmf.kernel()
        self.assertTrue(kmf.converged)

        res = dielectric.eval_dielectric(kmf, tol=1e-8, return_details=True)
        eps = res.epsilon_inf
        np.testing.assert_allclose(eps, eps.T, atol=2e-7)
        np.testing.assert_allclose(eps, np.eye(3) * np.trace(eps) / 3, atol=2e-5)
        self.assertTrue(np.all(np.linalg.eigvalsh(eps) > 1))
        self.assertLess(res.residual_norm.max(), 1e-8)

    def test_anisotropic_and_phase_invariance(self):
        coeff_orig = mf.mo_coeff.get().copy()
        res = dielectric.eval_dielectric(mf, tol=1e-8, return_details=True)
        np.testing.assert_array_equal(mf.mo_coeff.get(), coeff_orig)

        eps = res.epsilon_inf
        eigs = np.linalg.eigvalsh(eps)
        np.testing.assert_allclose(eps, eps.T, atol=2e-7)
        self.assertGreater(eigs.min(), 1)
        self.assertGreater(np.ptp(eigs), 1e-4)
        np.testing.assert_allclose(
            res.chi_e, -4 * np.pi / cell.vol * res.energy_second, atol=1e-13)

        phases = np.exp(1j * np.random.default_rng(9).uniform(
            -np.pi, np.pi, size=mf.mo_occ.shape))
        rotated = mf.copy()
        rotated.mo_coeff = mf.mo_coeff * cp.asarray(phases[:, None])
        np.testing.assert_allclose(
            dielectric.eval_dielectric(rotated, tol=1e-8), eps, atol=2e-7)

    def test_backend_consistency(self):
        # Converge auxiliary basis for GDF vs exact RSJK comparison; MultiGrid
        # uses a uniform grid rather than Becke grids.
        auxbasis = {'He': [[l, (e, 1.)] for l in range(4)
                           for e in .1 * 2 ** np.arange(7)]}
        mf_gdf = dft.KRKS(cell, kpts, xc='lda,vwn').density_fit(auxbasis=auxbasis)
        mf_gdf.conv_tol = 1e-13
        mf_gdf.conv_tol_grad = 1e-10
        mf_gdf.kernel()

        mf_rsjk = dft.KRKS(cell, kpts, xc='lda,vwn')
        mf_rsjk.rsjk = PBCJKMatrixOpt(cell)
        mf_rsjk.j_engine = PBCJMatrixOpt(cell)
        mf_rsjk.conv_tol = 1e-13
        mf_rsjk.conv_tol_grad = 1e-10
        mf_rsjk.kernel()

        eps_mg = dielectric.eval_dielectric(mf, tol=1e-8)
        eps_gdf = dielectric.eval_dielectric(mf_gdf, tol=1e-8)
        eps_rsjk = dielectric.eval_dielectric(mf_rsjk, tol=1e-8)
        np.testing.assert_allclose(eps_gdf, eps_rsjk, atol=2e-6)
        np.testing.assert_allclose(eps_mg, eps_gdf, atol=2e-3, rtol=2e-3)

    def test_unconverged_scf_raises(self):
        unconv = mf.copy()
        unconv.converged = False
        with self.assertRaisesRegex(ValueError, 'Converge'):
            dielectric.eval_dielectric(unconv)


if __name__ == '__main__':
    print("Full tests for dielectric...")
    unittest.main()
