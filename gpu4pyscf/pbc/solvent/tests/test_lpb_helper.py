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
import numpy as np
import cupy as cp
from gpu4pyscf.pbc.solvent import lpb_helper

XP = cp if cp.cuda.is_available() else np


def _to_numpy(arr):
    return arr.get() if isinstance(arr, cp.ndarray) else np.asarray(arr)


class KnownValues(unittest.TestCase):
    def test_operator_adjoint_symmetry(self):
        a = np.array([[9.0, 1.5, 0.0],
                      [0.0, 8.5, 1.0],
                      [0.0, 0.0, 10.0]])
        mesh = (20, 21, 22)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh, xp=XP)
        rng = np.random.default_rng(42)
        eps = XP.asarray(1.0 + 77.3 * rng.uniform(0.0, 1.0, size=mesh))
        kappa_sq = XP.asarray(2.0 * rng.uniform(0.0, 1.0, size=mesh))
        u = XP.asarray(rng.standard_normal(mesh))
        v = XP.asarray(rng.standard_normal(mesh))

        for ksq in (None, kappa_sq):
            au = lpb_helper.apply_lpb_operator(u, eps, gv1, kappa_sq=ksq)
            av = lpb_helper.apply_lpb_operator(v, eps, gv1, kappa_sq=ksq)
            lhs = float(XP.sum(u * av))
            rhs = float(XP.sum(au * v))
            self.assertLess(abs(lhs - rhs) / abs(lhs), 1e-14)

    def test_vacuum_limit_and_neutrality_guard(self):
        a = np.diag([10.0, 10.0, 10.0])
        vol = 1000.0
        mesh = (25, 25, 25)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh, xp=XP)
        coords = lpb_helper.uniform_grid_coords(a, mesh, xp=XP)

        r1 = XP.linalg.norm(coords - XP.asarray([-0.8, 0.0, 0.0]), axis=-1)
        r2 = XP.linalg.norm(coords - XP.asarray([0.8, 0.0, 0.0]), axis=-1)
        rho = XP.exp(-2.0 * r1**2) - XP.exp(-2.0 * r2**2)
        rho = rho - XP.mean(rho)

        eps_vac = XP.ones(mesh, dtype=np.float64)
        phi, info = lpb_helper.solve_lpb(rho, eps_vac, gv1, cell_vol=vol, tol=1e-13)
        phi_vac = lpb_helper.solve_vacuum_poisson(rho, gv1, cell_vol=vol)

        self.assertTrue(info['converged'])
        self.assertAlmostEqual(float(XP.mean(phi)), 0.0, delta=1e-14)
        np.testing.assert_allclose(_to_numpy(phi), _to_numpy(phi_vac), atol=1e-13)

        with self.assertRaises(ValueError):
            lpb_helper.solve_lpb(rho + 0.05, eps_vac, gv1, cell_vol=vol)

    def test_1d_smooth_dielectric_analytic(self):
        lz = 12.0
        a = np.diag([4.0, 4.0, lz])
        vol = float(np.linalg.det(a))
        mesh = (7, 7, 45)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh, xp=XP)
        z = lpb_helper.uniform_grid_coords(a, mesh, xp=XP)[..., 2]

        k = 2.0 * np.pi / lz
        eps0, eps1 = 40.0, 38.0
        eps = eps0 + eps1 * XP.cos(k * z)
        phi_exact = XP.cos(k * z) + 0.5 * XP.sin(2.0 * k * z)

        dphi = -k * XP.sin(k * z) + k * XP.cos(2.0 * k * z)
        d2phi = -k**2 * XP.cos(k * z) - 2.0 * k**2 * XP.sin(2.0 * k * z)
        deps = -eps1 * k * XP.sin(k * z)
        rho = -(deps * dphi + eps * d2phi) / (4.0 * np.pi)

        phi, info = lpb_helper.solve_lpb(rho, eps, gv1, cell_vol=vol, tol=1e-13)
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(_to_numpy(phi), _to_numpy(phi_exact), atol=1e-11)

    def test_lpb_charged_analytic_and_neutrality(self):
        a = np.diag([9.0, 9.0, 9.0])
        vol = float(np.linalg.det(a))
        mesh = (23, 23, 23)
        gv1 = lpb_helper.get_rfft_gvectors(a, mesh, xp=XP)
        coords = lpb_helper.uniform_grid_coords(a, mesh, xp=XP)

        # Uniform LPB Green's function check (including G=0 charged mode)
        eps_b = 78.3
        kappa_d = 0.2
        r2 = XP.sum(coords * coords, axis=-1)
        rho = XP.exp(-1.5 * r2)

        eps_uni = XP.full(mesh, eps_b, dtype=np.float64)
        ksq_uni = XP.full(mesh, eps_b * kappa_d**2, dtype=np.float64)
        phi_num, info = lpb_helper.solve_lpb(
            rho, eps_uni, gv1, kappa_sq=ksq_uni, cell_vol=vol, tol=1e-13)

        g1_sq = XP.sum(gv1 * gv1, axis=-1)
        rho_hat = XP.fft.rfftn(rho, axes=(0, 1, 2))
        phi_ref = XP.fft.irfftn(
            4.0 * np.pi * rho_hat / (eps_b * (g1_sq + kappa_d**2)),
            s=mesh, axes=(0, 1, 2))
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(_to_numpy(phi_num), _to_numpy(phi_ref), atol=1e-12)

        # Inhomogeneous cavity ionic screening neutrality: int(rho + rho_ion) dr = 0
        s_ion = 0.5 * (1.0 + XP.tanh((XP.sqrt(r2) - 2.5) / 0.5))
        eps_inhom = 1.0 + (eps_b - 1.0) * s_ion
        ksq_inhom = (eps_b * kappa_d**2) * s_ion
        phi_inhom, _ = lpb_helper.solve_lpb(
            rho, eps_inhom, gv1, kappa_sq=ksq_inhom, cell_vol=vol, tol=1e-13)
        rho_ion = -ksq_inhom * phi_inhom / (4.0 * np.pi)
        dv = vol / rho.size
        q_total = float(XP.sum(rho + rho_ion)) * dv
        self.assertAlmostEqual(q_total, 0.0, delta=1e-11)


if __name__ == '__main__':
    print('Full test for periodic LPB / Poisson FFT-PCG helper.')
    unittest.main()
