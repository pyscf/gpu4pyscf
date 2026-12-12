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
from gpu4pyscf.pbc.solvent import lpb_helper


class KnownValues(unittest.TestCase):
    def test_operator_adjoint_symmetry(self):
        a = cp.array([[9.0, 1.5, 0.0],
                      [0.0, 8.5, 1.0],
                      [0.0, 0.0, 10.0]])
        mesh = (20, 21, 22)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh)
        rng = cp.random.RandomState(42)
        eps = 1.0 + 77.3 * rng.uniform(0.0, 1.0, size=mesh)
        u = rng.standard_normal(mesh)
        v = rng.standard_normal(mesh)

        au = lpb_helper.apply_poisson_operator(u, eps, gv1)
        av = lpb_helper.apply_poisson_operator(v, eps, gv1)
        lhs = float(cp.sum(u * av))
        rhs = float(cp.sum(au * v))
        self.assertLess(abs(lhs - rhs) / abs(lhs), 1e-14)

    def test_vacuum_limit_and_neutrality_guard(self):
        a = cp.diag([10.0, 10.0, 10.0])
        vol = 1000.0
        mesh = (25, 25, 25)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh)
        coords = lpb_helper.uniform_grid_coords(a, mesh)

        r1 = cp.linalg.norm(coords - cp.asarray([-0.8, 0.0, 0.0]), axis=-1)
        r2 = cp.linalg.norm(coords - cp.asarray([0.8, 0.0, 0.0]), axis=-1)
        rho = cp.exp(-2.0 * r1**2) - cp.exp(-2.0 * r2**2)
        rho = rho - cp.mean(rho)

        eps_vac = cp.ones(mesh, dtype=cp.float64)
        phi, info = lpb_helper.solve_poisson(rho, eps_vac, gv1, cell_vol=vol, tol=1e-13)
        phi_vac = lpb_helper.solve_vacuum_poisson(rho, gv1, cell_vol=vol)

        self.assertTrue(info['converged'])
        self.assertAlmostEqual(float(cp.mean(phi)), 0.0, delta=1e-14)
        cp.testing.assert_allclose(phi, phi_vac, atol=1e-13)

        with self.assertRaises(ValueError):
            lpb_helper.solve_poisson(rho + 0.05, eps_vac, gv1, cell_vol=vol)

    def test_1d_smooth_dielectric_analytic(self):
        lz = 12.0
        a = cp.diag([4.0, 4.0, lz])
        vol = float(cp.linalg.det(a))
        mesh = (7, 7, 45)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh)
        z = lpb_helper.uniform_grid_coords(a, mesh)[..., 2]

        k = 2.0 * cp.pi / lz
        eps0, eps1 = 40.0, 38.0
        eps = eps0 + eps1 * cp.cos(k * z)
        phi_exact = cp.cos(k * z) + 0.5 * cp.sin(2.0 * k * z)

        dphi = -k * cp.sin(k * z) + k * cp.cos(2.0 * k * z)
        d2phi = -k**2 * cp.cos(k * z) - 2.0 * k**2 * cp.sin(2.0 * k * z)
        deps = -eps1 * k * cp.sin(k * z)
        rho = -(deps * dphi + eps * d2phi) / (4.0 * cp.pi)

        phi, info = lpb_helper.solve_poisson(rho, eps, gv1, cell_vol=vol, tol=1e-13)
        self.assertTrue(info['converged'])
        cp.testing.assert_allclose(phi, phi_exact, atol=1e-11)

    def test_uniform_dielectric_and_warm_start(self):
        a = cp.diag([10.0, 10.0, 10.0])
        vol = float(cp.linalg.det(a))
        mesh = (25, 25, 25)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh)
        coords = lpb_helper.uniform_grid_coords(a, mesh)

        eps_b = 78.3
        r1 = cp.linalg.norm(coords - cp.asarray([-0.8, 0.0, 0.0]), axis=-1)
        r2 = cp.linalg.norm(coords - cp.asarray([0.8, 0.0, 0.0]), axis=-1)
        rho = cp.exp(-1.8 * r1**2) - cp.exp(-1.8 * r2**2)
        rho = rho - cp.mean(rho)

        eps_uni = cp.full(mesh, eps_b, dtype=cp.float64)
        phi_ref = lpb_helper.solve_vacuum_poisson(rho, gv1, vol) / eps_b
        for preconditioner in lpb_helper.VALID_PRECONDITIONERS:
            phi_num, info = lpb_helper.solve_poisson(
                rho, eps_uni, gv1, vol, tol=1e-13,
                preconditioner=preconditioner)
            self.assertTrue(info['converged'])
            cp.testing.assert_allclose(phi_num, phi_ref, atol=1e-12)
            phi_warm, info = lpb_helper.solve_poisson(
                rho, eps_uni, gv1, vol, phi0=phi_ref + 2.0, tol=1e-12,
                preconditioner=preconditioner)
            # Removing a constant offset can require one roundoff cleanup step.
            self.assertTrue(info['converged'])
            self.assertLessEqual(info['niter'], 1)
            cp.testing.assert_allclose(phi_warm, phi_ref, atol=1e-12)

        with self.assertRaises(ValueError):
            lpb_helper.solve_vacuum_poisson(rho + 0.05, gv1, vol)
        with self.assertRaises(ValueError):
            lpb_helper.solve_poisson(rho + 0.05, eps_uni, gv1, vol)
        phi_zero, info = lpb_helper.solve_poisson(
            cp.zeros(mesh), eps_uni, gv1, vol)
        self.assertEqual(info['niter'], 0)
        cp.testing.assert_allclose(phi_zero, 0.0)


if __name__ == '__main__':
    print('Full test for charge-neutral periodic salt-free Poisson FFT-PCG helper.')
    unittest.main()
